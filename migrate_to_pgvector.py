"""
把 data/ 目录下已有的文件索引（index.json + embeddings.npy）导入 PostgreSQL 的 pgvector 表。

为什么要这一步：文件后端已经算好的 1783 个向量可以直接搬进数据库，不用重新调用 embedding 接口。
运行：python migrate_to_pgvector.py    （需要先 docker compose up -d，并在 .env 里设置 INDEX_BACKEND=pgvector）
导入后运行 python verify_stores.py 核对。
"""
import asyncio
import json
import time

import numpy as np

from app.config import EMB_PATH, INDEX_PATH, settings
from app.index import make_index


async def main():
    if settings.index_backend != "pgvector":
        raise SystemExit("当前 INDEX_BACKEND 不是 pgvector。请先在 .env 里设置 INDEX_BACKEND=pgvector")
    if not (INDEX_PATH.exists() and EMB_PATH.exists()):
        raise SystemExit("data/ 下没有文件索引，请先在 INDEX_BACKEND=file 时运行 python ingest.py")
    payload = json.loads(INDEX_PATH.read_text("utf-8"))
    emb = np.load(EMB_PATH)
    parents, children, rows = payload["parents"], payload["children"], payload["emb_rows"]
    vectors = {h: emb[row] for h, row in rows.items() if row < len(emb)}
    print(f"文件索引：{len(parents)} 个父块，{len(children)} 个子块，{len(vectors)} 个向量（{emb.shape[1]} 维）")
    if emb.shape[1] != settings.embed_dim:
        raise SystemExit(f"向量维度 {emb.shape[1]} 与 .env 里的 EMBED_DIM={settings.embed_dim} 不一致，请先改成一致的值")

    t0 = time.perf_counter()
    index = make_index()
    await index.persist(parents, children, vectors)
    print(f"已导入 PostgreSQL，用时 {time.perf_counter() - t0:.1f}s：{index.table_counts()}")
    print("原文件索引原样保留在 data/ 下，没有改动。")


if __name__ == "__main__":
    asyncio.run(main())
