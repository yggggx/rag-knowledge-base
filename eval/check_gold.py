"""
检查评测集 gold 引用是否在索引里有效（只读，不修改任何文件）。运行：python eval/check_gold.py
gold.pid 不在 parents 表里的题，检索指标必然为 0，需要先跑 fix_gold.py 修引用。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.pgvector_store import PgVectorIndex  # noqa: E402

HERE = Path(__file__).parent


def main():
    items = json.loads((HERE / "qa_set.json").read_text("utf-8"))
    idx = PgVectorIndex()
    idx.load()
    import psycopg
    conn = psycopg.connect(settings.pg_dsn, autocommit=True)
    cur = conn.cursor()
    missing = []
    for it in items:
        cur.execute("select 1 from parents p where p.kb=%s and p.pid=%s "
                    "and exists (select 1 from children c where c.kb=p.kb and c.pid=p.pid)", (idx.kb, it["gold"]["pid"]))
        if cur.fetchone() is None:
            missing.append((it["id"], it.get("repo", "?"), it["gold"]["doc_id"], it["gold"]["title"]))
    print(f"{len(items)} 题中 gold 有效 {len(items) - len(missing)}，失效 {len(missing)}")
    for m in missing:
        print("  失效:", m)


if __name__ == "__main__":
    main()
