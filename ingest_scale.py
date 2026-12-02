"""
大规模语料导入：分批向量化、分批写入数据库。运行：python ingest_scale.py

和 ingest.py 的区别：ingest.py 把所有新切片算完向量后一次性写入；语料有几万个切片时要算二十多分钟，
中途被打断就得从头再来。这个脚本每算完一批（默认 8000 个）就写一次数据库，重跑时只处理还没算过的部分。

注意：分批写入期间不清理「已不存在的旧块」，等全部写完后的最后一次 persist 才清理。
"""
import asyncio
import time

from app import llm
from app.config import settings
from app.index import make_index
from app.sources import load_corpus_async

BATCH = 8000


async def main():
    if not settings.has_key:
        raise SystemExit("还没有配置 API key")
    t0 = time.perf_counter()
    docs = await load_corpus_async()
    kinds = {}
    for d in docs:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    print(f"[1/3] 语料 {len(docs)} 篇：{kinds}（{time.perf_counter() - t0:.0f}s）", flush=True)
    if not docs:
        raise SystemExit("没有抓到任何文档")

    index = make_index()
    index.load()
    from app.chunker import chunk_document

    parents, children = {}, {}
    for doc in docs:
        for p in chunk_document(doc):
            parents[p["pid"]] = p
            for c in p["children"]:
                children[c["cid"]] = {"cid": c["cid"], "hash": c["hash"], "text": c["text"], "pid": p["pid"]}
    vectors = await index.existing_vectors(set(children))
    todo = [c for c in children.values() if c["hash"] not in vectors]
    print(f"[2/3] 父块 {len(parents)}，子块 {len(children)}；已有向量 {len(vectors)}，需要新算 {len(todo)}", flush=True)

    for i in range(0, len(todo), BATCH):
        part = todo[i : i + BATCH]
        t = time.perf_counter()
        for j in range(0, len(part), 64):
            batch = await llm.embed([c["text"] for c in part[j : j + 64]], stage="index_embed")
            for c, v in zip(part[j : j + 64], batch):
                vectors[c["hash"]] = __import__("numpy").asarray(v, dtype=__import__("numpy").float32)
        await index.persist_partial(parents, children, {c["hash"]: vectors[c["hash"]] for c in part})
        print(f"  {min(i + BATCH, len(todo))}/{len(todo)} 已写入（本批 {time.perf_counter() - t:.0f}s）", flush=True)

    from app import sources
    print(f"[3/3] 最终同步（{'有来源未完整读到，跳过清理' if sources.LAST_ERRORS else '清理已不存在的旧块'}）", flush=True)
    await index.persist(parents, children, vectors, cleanup=not sources.LAST_ERRORS)
    print(f"完成，用时 {time.perf_counter() - t0:.0f}s：{index.stats()}")
    if hasattr(index, "table_counts"):
        print(index.table_counts())


if __name__ == "__main__":
    asyncio.run(main())
