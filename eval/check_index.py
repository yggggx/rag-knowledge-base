"""索引完整性检查（只读）。运行：python eval/check_index.py
检查：父块没有子块 / 子块没有父块 / 子块缺向量 / gold 父块没有子块。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psycopg  # noqa: E402
from app.config import settings  # noqa: E402
from app.pgvector_store import PgVectorIndex  # noqa: E402

idx = PgVectorIndex()
idx.load()
print("stats:", idx.stats())
conn = psycopg.connect(settings.pg_dsn, autocommit=True)
cur = conn.cursor()
kb = idx.kb
cur.execute("select count(*) from parents p where kb=%s and not exists (select 1 from children c where c.kb=p.kb and c.pid=p.pid)", (kb,))
print("没有子块的父块:", cur.fetchone()[0])
cur.execute("select count(*) from children c where kb=%s and not exists (select 1 from parents p where p.kb=c.kb and p.pid=c.pid)", (kb,))
print("没有父块的子块:", cur.fetchone()[0])
cur.execute("select count(*) from children c where kb=%s and not exists (select 1 from child_vectors v where v.kb=c.kb and v.cid=c.cid)", (kb,))
print("缺向量的子块:", cur.fetchone()[0])
items = json.loads((Path(__file__).parent / "qa_set.json").read_text("utf-8"))
bad = []
for it in items:
    cur.execute("select count(*) from children where kb=%s and pid=%s", (kb, it["gold"]["pid"]))
    if cur.fetchone()[0] == 0:
        bad.append(it["id"])
print("gold 父块没有子块的题:", bad or "无")
