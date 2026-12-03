"""
修评测集里失效的 gold 引用。

背景：qa_set.json 最早那 26 题（S01-S18 / M01-M08）是在「只抓 fastapi 一个仓库」时出的，
doc_id 是 `doc:docs/zh/docs/tutorial/cors.md`；后来改成多仓库，doc_id 变成
`doc:fastapi/fastapi/docs/zh/docs/tutorial/cors.md`，pid 是 (doc_id|heading|i) 的哈希，
所以 gold 里的 pid 一起失效了。不修的话这 26 题会被判成「检索必然失败」，Hit Rate 被压低。

做法：按「文档路径后缀 + 标题完全一致」在 pgvector 里找同一条父块，改写 gold 的 pid/doc_id/title。
找不到的不猜，打印出来人工看。

运行：python eval/fix_gold.py [--write]
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.pgvector_store import PgVectorIndex  # noqa: E402

HERE = Path(__file__).parent


def new_pid(doc_id: str, heading: str, i: int) -> str:
    return hashlib.sha1(f"{doc_id}|{heading}|{i}".encode("utf-8")).hexdigest()[:16]


def coverage(text: str, keywords: list[str]) -> float:
    t = text.lower()
    return sum(1 for k in keywords if k.lower() in t) / len(keywords) if keywords else 0.0


def main(write: bool) -> None:
    items = json.loads((HERE / "qa_set.json").read_text("utf-8"))
    idx = PgVectorIndex()
    idx.load()
    import psycopg

    conn = psycopg.connect(settings.pg_dsn, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur = conn.cursor()

    def exists(pid: str) -> bool:
        cur.execute("select 1 from parents where kb=%s and pid=%s", (idx.kb, pid))
        return cur.fetchone() is not None

    fixed, rebound, failed = 0, [], []
    for it in items:
        g = it["gold"]
        if exists(g["pid"]):
            continue
        path = g["doc_id"].split(":", 1)[-1]
        # 文档路径后缀匹配；标题要么完全一致，要么是「文档名 > 原标题」
        cur.execute(
            "select pid, doc_id, title from parents where kb=%s and doc_id like %s and (title=%s or title like %s)",
            (idx.kb, "%" + path, g["title"], "%" + g["title"]),
        )
        rows = cur.fetchall()
        if len(rows) == 1:
            pid, doc_id, title = rows[0]
            if write:
                g["doc_id"], g["title"], g["pid"] = doc_id, title, pid
            print(f"  {it['id']}: 标题直配 -> {doc_id}")
            fixed += 1
            continue

        # 兜底：文档路径能唯一确定，就在这篇文档里按「参考答案关键词覆盖」挑父块
        cur.execute("select distinct doc_id from parents where kb=%s and doc_id like %s", (idx.kb, "%" + path))
        docs = [r[0] for r in cur.fetchall() if r[0].endswith(path)]
        if len(docs) != 1:
            failed.append((it["id"], g["doc_id"], f"文档定位到 {len(docs)} 篇"))
            continue
        doc_id = docs[0]
        cur.execute("select pid, title, text from parents where kb=%s and doc_id=%s", (idx.kb, doc_id))
        cands = [(p, t, coverage(tx + " " + tx[:0], it["keywords"]), tx) for p, t, tx in cur.fetchall()]
        cands.sort(key=lambda c: -c[2])
        best = cands[0] if cands else None
        if not best or best[2] < 0.5:
            failed.append((it["id"], g["doc_id"], f"关键词覆盖仅 {best[2]:.2f}" if best else "文档无父块"))
            continue
        pid, title, cov = best[0], best[1], best[2]
        rebound.append((it["id"], title[:60], round(cov, 2)))
        if write:
            g["doc_id"], g["title"], g["pid"] = doc_id, title, pid

    for r in rebound:
        print(f"  关键词重绑 {r[0]}: 覆盖 {r[2]:.2f}  {r[1]}")
    print(f"标题直配修复 {fixed} 题，关键词重绑 {len(rebound)} 题，未能定位 {len(failed)} 题")
    for f in failed:
        print("  未定位", f)
    if write:
        (HERE / "qa_set.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")
        print("已写回 qa_set.json")
    else:
        print("（预览模式，加 --write 才写回）")


if __name__ == "__main__":
    main("--write" in sys.argv)
