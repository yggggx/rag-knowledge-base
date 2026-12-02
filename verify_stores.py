"""
存储服务检查。运行：python verify_stores.py    （需要 docker compose up -d 之后运行）

  PostgreSQL：能否连接、vector 扩展版本、三张表的行数、HNSW 索引是否存在
  Redis：能否连接、是否支持服务端向量检索、缓存索引信息
  一致性：同一个问题，pgvector 检索出的前 20 个子块，与文件后端 NumPy 精确计算的结果重合多少
          （HNSW 是近似索引，排在后面的结果可能略有出入，所以看重合数而不是要求完全一致）
"""
import asyncio

import numpy as np
import psycopg
import redis

from app.config import EMB_PATH, INDEX_PATH, settings
from app.index import KnowledgeIndex, make_index
from app.qa import QAService

QUESTIONS = ["怎么让 FastAPI 允许来自特定端口的跨域请求？", "查询参数怎么设置成必填？", "BackgroundTasks 是做什么的？"]


def check_postgres() -> dict:
    with psycopg.connect(settings.pg_dsn, autocommit=True, connect_timeout=5) as conn:
        ext = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        if not ext:
            raise SystemExit("pgvector 扩展没有安装。请确认 docker-compose.yml 用的是 pgvector/pgvector 镜像")
        idx = conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'child_vectors'").fetchall()
        return {"pgvector 版本": ext[0], "child_vectors 上的索引": [i[0] for i in idx]}


def check_redis(cache) -> dict:
    cache.ping()
    server = {k.decode() if isinstance(k, bytes) else k: v for k, v in cache.client.info("server").items()}
    info = {"Redis 版本": server["redis_version"], "服务端向量检索": cache.server_search}
    if cache.server_search:
        info["缓存索引"] = {"名称": cache.index_name, "已缓存条目": cache.client.ft(cache.index_name).info().get("num_docs")}
    return info


async def check_consistency(pg) -> dict:
    """同一个问题向量，分别让 pgvector 和 NumPy 检索，比较前 20 个子块的重合数。"""
    file_index = KnowledgeIndex()
    if not file_index.load():
        return {"note": "data/ 下没有文件索引，跳过一致性检查"}
    out = {}
    for q in QUESTIONS:
        vec = await file_index._query_vector(q)
        pg_hits = [cid for cid, _ in await pg.vector_search(vec, 20)]
        np_hits = [cid for cid, _ in await file_index.vector_search(vec, 20)]
        out[q] = {"重合": len(set(pg_hits) & set(np_hits)), "/": len(np_hits)}
    return out


async def main():
    print(f"配置：INDEX_BACKEND={settings.index_backend}，CACHE_BACKEND={settings.cache_backend}")
    print("\n[PostgreSQL]")
    for k, v in check_postgres().items():
        print(f"  {k}：{v}")
    index = make_index()
    loaded = index.load()
    print(f"  索引加载：{'成功' if loaded else '失败（还没有导入数据，运行 python migrate_to_pgvector.py 或 python ingest.py）'}")
    if hasattr(index, "table_counts"):
        print(f"  表行数：{index.table_counts()}")
    print(f"  语料：{index.stats()}")

    print("\n[Redis]")
    qa = QAService(index)
    for k, v in check_redis(qa.cache).items():
        print(f"  {k}：{v}")

    print("\n[一致性] pgvector 前 20 条 与 NumPy 精确计算 前 20 条 的重合数")
    for k, v in (await check_consistency(index)).items():
        print(f"  {v}  {k}")


if __name__ == "__main__":
    asyncio.run(main())
