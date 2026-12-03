"""诊断 issues 语料：缓存重复、gold 失效原因。运行：python eval/diag_issues.py"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psycopg  # noqa: E402
from app.config import settings  # noqa: E402
from app.pgvector_store import PgVectorIndex  # noqa: E402

c = json.load(open("data/raw/issues/fastapi__fastapi.json", encoding="utf-8"))
ids = [x["id"] for x in c]
dup = [k for k, v in collections.Counter(ids).items() if v > 1]
print("fastapi 缓存", len(c), "重复id", dup)
x = next((i for i in c if i["id"] == "issue:16812"), None)
print("16812 in cache:", bool(x), "text len:", len(x["text"]) if x else None)

idx = PgVectorIndex()
idx.load()
conn = psycopg.connect(settings.pg_dsn, autocommit=True)
cur = conn.cursor()
cur.execute("select count(distinct doc_id) from parents where kb=%s and doc_id like 'issue:%%'", (idx.kb,))
print("DB issue docs:", cur.fetchone()[0])
cur.execute("select doc_id from parents where kb=%s and doc_id like 'issue:%%' group by doc_id order by doc_id desc limit 5", (idx.kb,))
print("top issue ids:", [r[0] for r in cur.fetchall()])
