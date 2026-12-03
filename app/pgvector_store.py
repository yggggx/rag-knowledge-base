"""
pgvector 存储后端：向量存在 PostgreSQL 里，由数据库做相似度检索。

表结构（三张表，kb 列用来区分不同的知识库，默认 main）：
  parents        父块：pid、所属文档、标题、原文链接、正文
  children       子块：cid（就是内容 hash）、正文、所属父块
  child_vectors  子块向量：cid + embedding vector(N)，上面建 HNSW 索引（余弦距离）

检索是一条 SQL：
    SELECT cid, 1 - (embedding <=> $1) AS score
    FROM child_vectors WHERE kb = $2 ORDER BY embedding <=> $1 LIMIT 20
`<=>` 是 pgvector 的余弦距离（1 - 余弦相似度）。HNSW 是近似索引：速度快，但和逐个精确计算相比，
排在末尾的结果可能略有出入。同一张表里 kb 不一样时用 WHERE 过滤，并开启 iterative_scan，
保证过滤后仍然能取满 k 条（需要 pgvector >= 0.8）。

PostgreSQL 里的扩展和表都在第一次连接时自动创建（CREATE ... IF NOT EXISTS）。
"""
import asyncio

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .config import STORE_HINT, settings
from .index import KnowledgeIndex

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS parents (
    kb     TEXT NOT NULL,
    pid    TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    title  TEXT,
    url    TEXT,
    kind   TEXT,
    text   TEXT,
    hash   TEXT,
    PRIMARY KEY (kb, pid)
);
CREATE TABLE IF NOT EXISTS children (
    kb   TEXT NOT NULL,
    cid  TEXT NOT NULL,
    text TEXT NOT NULL,
    pid  TEXT NOT NULL,
    PRIMARY KEY (kb, cid)
);
CREATE TABLE IF NOT EXISTS child_vectors (
    kb        TEXT NOT NULL,
    cid       TEXT NOT NULL,
    embedding vector({dim}) NOT NULL,
    PRIMARY KEY (kb, cid)
);
CREATE INDEX IF NOT EXISTS parents_doc_idx      ON parents (kb, doc_id);
CREATE INDEX IF NOT EXISTS children_pid_idx     ON children (kb, pid);
CREATE INDEX IF NOT EXISTS child_vectors_hnsw   ON child_vectors USING hnsw (embedding vector_cosine_ops);
"""


class PgVectorIndex(KnowledgeIndex):
    def __init__(self, kb: str = "main", dsn: str | None = None):
        super().__init__()
        self.kb = kb
        self.dsn = dsn or settings.pg_dsn
        self._conn: psycopg.Connection | None = None

    # ---------- 连接 ----------
    def _connect(self) -> psycopg.Connection:
        if self._conn is not None and not self._conn.closed:
            return self._conn
        try:
            conn = psycopg.connect(self.dsn, autocommit=True, connect_timeout=5)
        except psycopg.OperationalError as exc:
            raise RuntimeError(f"连接 PostgreSQL 失败（{self.dsn}）：{exc}。{STORE_HINT}") from exc
        try:
            # 先建扩展（vector 类型随之出现），再注册类型适配器
            conn.execute(DDL.format(dim=settings.embed_dim))
            register_vector(conn)  # 让 psycopg 认识 vector 类型：numpy 数组直接当参数传
            # 过滤 kb 之后仍要取满 k 条；ef_search 越大越准、越慢
            conn.execute("SET hnsw.iterative_scan = relaxed_order")
            conn.execute("SET hnsw.ef_search = 100")
        except psycopg.Error as exc:
            raise RuntimeError(f"初始化 pgvector 失败：{exc}。{STORE_HINT}") from exc
        self._conn = conn
        return conn

    def _rows(self, sql: str, args=()) -> list[tuple]:
        return self._connect().execute(sql, args).fetchall()

    # ---------- 存储后端接口 ----------
    def load(self) -> bool:
        rows = self._rows("SELECT pid, doc_id, title, url, kind, text, hash FROM parents WHERE kb = %s", (self.kb,))
        if not rows:
            return False
        self.parents = {r[0]: {"pid": r[0], "doc_id": r[1], "title": r[2], "url": r[3], "kind": r[4], "text": r[5], "hash": r[6]}
                        for r in rows}
        self.children = {r[0]: {"cid": r[0], "hash": r[0], "text": r[1], "pid": r[2]}
                         for r in self._rows("SELECT cid, text, pid FROM children WHERE kb = %s", (self.kb,))}
        # 向量留在数据库里，不加载进内存（这正是用 pgvector 的意义）
        self.emb, self.emb_rows = None, {}
        self._rebuild_bm25()
        return True

    async def existing_vectors(self, hashes: set[str]) -> dict[str, np.ndarray]:
        if not hashes:
            return {}
        rows = await asyncio.to_thread(
            self._rows, "SELECT cid, embedding FROM child_vectors WHERE kb = %s AND cid = ANY(%s)", (self.kb, sorted(hashes)))
        # psycopg 返回的是 pgvector.Vector 对象，要先转成 NumPy 数组才能参与后面的矩阵运算
        return {r[0]: np.asarray(r[1].to_numpy(), dtype=np.float32) for r in rows}

    async def persist(self, parents: dict, children: dict, vectors: dict[str, np.ndarray], cleanup: bool = True) -> None:
        await self._write(parents, children, vectors, cleanup=cleanup)

    async def persist_partial(self, parents: dict, children: dict, vectors: dict[str, np.ndarray]) -> None:
        """分批导入时用：只写入这一批，不清理旧块（否则还没处理到的块会被当成「已不存在」删掉）。
        也不改内存里的 parents / children，等最后一次 persist 统一加载。"""
        await self._write(parents, children, vectors, cleanup=False)

    async def _write(self, parents: dict, children: dict, vectors: dict[str, np.ndarray], cleanup: bool) -> None:
        """一次事务里写完：父块 / 子块 upsert，新向量插入，cleanup 时再删掉这次重建中已经不存在的块。
        只写入有变化的行：文本没变的子块、向量没变的子块都跳过，这样几万个块的重建也只需要几秒。"""
        old_children, old_parents = self.children, self.parents
        # 子块要不要重写：新出现的，或者正文没变但父块换了（doc_id / 标题层级变了导致 pid 变）
        changed_children = [c for c in children.values()
                            if c["cid"] not in old_children or old_children[c["cid"]].get("pid") != c["pid"]]
        changed_parents = [p for p in parents.values()
                           if p["pid"] not in old_parents or old_parents[p["pid"]].get("hash") != p.get("hash")]
        new_vectors = [(self.kb, h, v) for h, v in vectors.items() if h not in old_children]

        def work():
            with self._connect().transaction():
                cur = self._conn.cursor()
                cur.executemany(
                    "INSERT INTO parents (kb, pid, doc_id, title, url, kind, text, hash) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (kb, pid) DO UPDATE SET doc_id = EXCLUDED.doc_id, title = EXCLUDED.title, url = EXCLUDED.url, "
                    "kind = EXCLUDED.kind, text = EXCLUDED.text, hash = EXCLUDED.hash",
                    [(self.kb, p["pid"], p["doc_id"], p["title"], p["url"], p["kind"], p["text"], p.get("hash"))
                     for p in changed_parents],
                )
                cur.executemany(
                    "INSERT INTO children (kb, cid, text, pid) VALUES (%s, %s, %s, %s) "
                    "ON CONFLICT (kb, cid) DO UPDATE SET text = EXCLUDED.text, pid = EXCLUDED.pid",
                    [(self.kb, c["cid"], c["text"], c["pid"]) for c in changed_children],
                )
                # 同一个 hash 对应同一段文本，向量不会变，所以只插入新出现的 hash
                cur.executemany(
                    "INSERT INTO child_vectors (kb, cid, embedding) VALUES (%s, %s, %s) ON CONFLICT (kb, cid) DO NOTHING",
                    new_vectors,
                )
                # 文档被删除或修改后，旧的块不再出现在这次结果里：从数据库移除（分批导入期间跳过）
                if cleanup:
                    self._conn.execute("DELETE FROM child_vectors WHERE kb = %s AND cid <> ALL(%s)", (self.kb, sorted(vectors)))
                    self._conn.execute("DELETE FROM children WHERE kb = %s AND cid <> ALL(%s)", (self.kb, sorted(children)))
                    self._conn.execute("DELETE FROM parents WHERE kb = %s AND pid <> ALL(%s)", (self.kb, sorted(parents)))

        await asyncio.to_thread(work)
        if not cleanup:
            return
        self.persist_stats = {"parents_changed": len(changed_parents), "children_changed": len(changed_children),
                              "vectors_inserted": len(new_vectors)}
        self.emb, self.emb_rows = None, {}
        # 没有任何块变化（文档只是被重新检查了一遍）：跳过重建关键词索引，几万个块的重建要几十秒。
        # 新块集合是旧集合的子集（有来源没读到）时也保持内存里的索引不变
        if not changed_children and set(children) <= set(old_children):
            self.parents = parents if set(children) == set(old_children) else self.parents
            return
        # 关键词索引的重建是 CPU 密集的，放到线程里做，建好后再整体替换，问答请求不会被卡住
        from .index import build_bm25

        bm25, cid_list = await asyncio.to_thread(build_bm25, children)
        self.parents, self.children, self.bm25, self.cid_list = parents, children, bm25, cid_list

    async def vector_search(self, q_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        rows = await asyncio.to_thread(
            self._rows,
            "SELECT cid, 1 - (embedding <=> %s) AS score FROM child_vectors WHERE kb = %s ORDER BY embedding <=> %s LIMIT %s",
            (q_vec, self.kb, q_vec, k),
        )
        return [(r[0], float(r[1])) for r in rows]

    def table_counts(self) -> dict:
        """三张表在这个知识库下的行数，verify_stores.py 用它核对数据是否写全。"""
        one = lambda t: self._rows(f"SELECT count(*) FROM {t} WHERE kb = %s", (self.kb,))[0][0]  # noqa: E731
        return {"parents": one("parents"), "children": one("children"), "child_vectors": one("child_vectors")}
