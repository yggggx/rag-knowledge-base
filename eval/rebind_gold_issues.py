"""
把评测集里旧格式 issue gold（issue:编号）重绑到新格式（issue:repo#编号）的父块。运行：python eval/rebind_gold_issues.py [--write]

issue id 格式从 issue:15535 换成 issue:fastapi/fastapi#15535 后，pid（doc_id|标题|序号 的哈希）跟着变，
gold 里的旧 pid 失效。这里按「新 doc_id + 标题一致」找父块；一篇 issue 有多个父块时按参考答案关键词覆盖挑最相关的。
只处理索引里确实存在新 doc_id 的题；找不到的不猜，打印出来。
"""
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psycopg  # noqa: E402
from app.config import settings  # noqa: E402
from app.pgvector_store import PgVectorIndex  # noqa: E402

HERE = Path(__file__).parent


def coverage(text: str, keywords: list[str]) -> float:
    t = text.lower()
    return sum(1 for k in keywords if k.lower() in t) / len(keywords) if keywords else 0.0


def main(write: bool):
    items = json.loads((HERE / "qa_set.json").read_text("utf-8"))
    idx = PgVectorIndex()
    idx.load()
    conn = psycopg.connect(settings.pg_dsn, autocommit=True)
    cur = conn.cursor()
    fixed, failed = 0, []
    for it in items:
        g = it["gold"]
        cur.execute("select 1 from parents where kb=%s and pid=%s", (idx.kb, g["pid"]))
        if cur.fetchone():
            continue
        m = re.match(r"issue:(?:(?P<repo>[\w.-]+/[\w.-]+)#)?(?P<num>\d+)$", g["doc_id"])
        if not m:
            failed.append((it["id"], g["doc_id"], "非 issue"))
            continue
        repo = m.group("repo") or "fastapi/fastapi"
        new_doc = f"issue:{repo}#{m.group('num')}"
        cur.execute("select pid, title, text from parents where kb=%s and doc_id=%s", (idx.kb, new_doc))
        rows = cur.fetchall()
        if not rows:
            failed.append((it["id"], new_doc, "索引里没有"))
            continue
        exact = [r for r in rows if r[1] == g["title"]]
        cands = exact or rows
        best = max(cands, key=lambda r: coverage(r[2], it.get("keywords", [])))
        pid, title, _ = best
        if write:
            g["pid"], g["doc_id"], g["title"] = pid, new_doc, title
        fixed += 1
        print(f"  {it['id']}: {g['doc_id']} -> {new_doc}  ({title[:50]})")
    print(f"重绑 {fixed} 题，失败 {len(failed)} 题")
    for f in failed:
        print("  失败:", f)
    if write:
        (HERE / "qa_set.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")
        print("已写回 qa_set.json")
    else:
        print("（预览，加 --write 写回）")


if __name__ == "__main__":
    main("--write" in sys.argv)
