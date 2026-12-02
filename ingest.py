"""
构建索引。运行：python ingest.py
第一次会从 GitHub 抓文档并给所有子块算向量（几千个块，几分钟）；
之后再运行只会给内容变了的块重新算向量。
"""
import asyncio
import time

from app import llm
from app.config import settings
from app.index import make_index
from app.sources import load_corpus_async


async def main():
    if not settings.has_key:
        raise SystemExit("还没有配置 API key。把仓库根目录 .env 里的 SILICONFLOW_API_KEY 换成你自己的 key")
    t0 = time.perf_counter()
    print("[1/2] 加载语料（多仓库文档 + issues）")
    docs = await load_corpus_async()
    kinds = {}
    for d in docs:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    print(f"  共 {len(docs)} 篇：{kinds}")
    if not docs:
        raise SystemExit("没有抓到任何文档，检查 .env 里的 GITHUB_REPO / GITHUB_DOCS_PATH")

    print("[2/2] 切分并向量化（按块增量：内容没变的块直接复用）")
    index = make_index()
    index.load()
    stats = await index.build(docs)
    where = "PostgreSQL（pgvector）" if settings.index_backend == "pgvector" else "data/ 目录下的索引文件"
    print(f"完成，用时 {time.perf_counter() - t0:.1f}s。索引保存在 {where}。")
    print(stats)


if __name__ == "__main__":
    asyncio.run(main())
