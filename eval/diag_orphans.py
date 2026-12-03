"""抽样看孤儿父块/子块是什么。运行：python eval/diag_orphans.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psycopg  # noqa: E402
from app.config import settings  # noqa: E402
from app.pgvector_store import PgVectorIndex  # noqa: E402

idx = PgVectorIndex()
idx.load()
conn = psycopg.connect(settings.pg_dsn, autocommit=True)
cur = conn.cursor()
kb = idx.kb
print("=== 没有子块的父块（抽样 8）===")
cur.execute("select pid, doc_id, title, length(text) from parents p where kb=%s and not exists "
            "(select 1 from children c where c.kb=p.kb and c.pid=p.pid) limit 8", (kb,))
for r in cur.fetchall():
    print(" ", r)
print("=== 没有父块的子块（抽样 8）===")
cur.execute("select cid, pid, left(text, 60) from children c where kb=%s and not exists "
            "(select 1 from parents p where p.kb=c.kb and p.pid=c.pid) limit 8", (kb,))
for r in cur.fetchall():
    print(" ", r)
print("=== 各 kb 的行数 ===")
for t in ("parents", "children", "child_vectors"):
    cur.execute(f"select kb, count(*) from {t} group by kb")
    print(" ", t, cur.fetchall())
