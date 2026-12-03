"""
索引一致性修复：把 children.pid 按当前语料重新算一遍。

为什么需要：增量导入只更新「新出现的子块」，如果某个父块的 pid 变了（doc_id 改了、
标题层级改了），而子块正文没变，children 表里那条记录的 pid 就会停留在旧值，
于是检索命中子块后去 parents 里查不到父块 —— 报 KeyError。

运行：python repair_index.py          （只报告）
     python repair_index.py --fix    （写回）
"""
import asyncio
import sys

import psycopg

from app.chunker import chunk_document
from app.config import settings
from app.sources import load_corpus_async


async def main(fix: bool) -> None:
    docs = await load_corpus_async(log=lambda *a: None)
    parents: dict[str, dict] = {}
    child_pid: dict[str, str] = {}
    for doc in docs:
        for p in chunk_document(doc):
            parents[p["pid"]] = p
            for c in p["children"]:
                child_pid[c["cid"]] = p["pid"]
    print(f"语料切分：父块 {len(parents)}，子块 {len(child_pid)}")

    conn = psycopg.connect(settings.pg_dsn, autocommit=True)
    cur = conn.cursor()
    cur.execute("select pid from parents where kb=%s", ("main",))
    db_parents = {r[0] for r in cur.fetchall()}
    cur.execute("select cid, pid from children where kb=%s", ("main",))
    db_children = dict(cur.fetchall())
    print(f"库里：父块 {len(db_parents)}，子块 {len(db_children)}")

    extra_p = db_parents - set(parents)
    miss_p = set(parents) - db_parents
    extra_c = set(db_children) - set(child_pid)
    miss_c = set(child_pid) - set(db_children)
    drift = {cid: child_pid[cid] for cid in set(db_children) & set(child_pid) if db_children[cid] != child_pid[cid]}
    print(f"父块 多 {len(extra_p)} / 缺 {len(miss_p)}；子块 多 {len(extra_c)} / 缺 {len(miss_c)}；pid 需纠正 {len(drift)}")

    if not fix:
        print("（只报告，加 --fix 写回）")
        return

    with conn.transaction():
        if drift:
            cur.executemany("update children set pid=%s where kb=%s and cid=%s",
                            [(pid, "main", cid) for cid, pid in drift.items()])
        if extra_c:
            cur.execute("delete from child_vectors where kb=%s and cid = any(%s)", ("main", sorted(extra_c)))
            cur.execute("delete from children where kb=%s and cid = any(%s)", ("main", sorted(extra_c)))
        if extra_p:
            cur.execute("delete from parents where kb=%s and pid = any(%s)", ("main", sorted(extra_p)))
    cur.execute("select count(*) from children c where not exists "
                "(select 1 from parents p where p.kb=c.kb and p.pid=c.pid)")
    print("修复后仍悬空的子块：", cur.fetchone()[0])
    cur.execute("select count(*) from parents where kb=%s", ("main",))
    print("父块", cur.fetchone()[0])
    cur.execute("select count(*) from children where kb=%s", ("main",))
    print("子块", cur.fetchone()[0])


if __name__ == "__main__":
    asyncio.run(main("--fix" in sys.argv))
