"""
语义缓存：问题足够像，就直接复用上次的答案，省掉检索、生成答案和更新摘要这三步（约占一次问答 97% 的 token）。

两种实现（.env 里 CACHE_BACKEND 选择），接口完全一样：
  RedisSemanticCache   存 Redis。用 Redis 8 查询引擎的 HNSW 向量索引找最像的历史问题；
                       命中 / 未命中次数也记在 Redis 里，服务重启后缓存和统计都还在。
  MemorySemanticCache  存进程内存。重启即清空；不需要任何服务，单机演示够用。

「足够像」的判定：问题向量与历史问题向量的余弦相似度 >= 阈值（默认 0.95）。
阈值是精确率和命中率的权衡：调低会命中更多，但可能把两个不同的问题当成同一个，返回错误的答案。
eval/eval_cost.py 里有阈值扫描。
"""
import hashlib
import json
import time

import numpy as np
import redis
from redis.commands.search.query import Query

from .config import STORE_HINT, settings


def _text(value) -> str:
    """Redis 客户端按原始字节返回（因为向量字段是二进制），文本字段在这里统一转成 str。"""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


class MemorySemanticCache:
    """进程内实现：按字符串完全相同才算命中太苛刻，这里改成问题向量足够接近就算同一个问题。"""

    backend = "memory"

    def __init__(self, threshold: float, max_size: int = 300):
        self.threshold, self.max_size = threshold, max_size
        self.items: list[dict] = []  # {"vec","query","answer","sources"}
        self.hits = self.misses = 0

    def lookup(self, qvec: np.ndarray) -> dict | None:
        best, best_score = None, -1.0
        for it in self.items:
            s = float(np.dot(it["vec"], qvec))
            if s > best_score:
                best, best_score = it, s
        if best is not None and best_score >= self.threshold:
            self.hits += 1
            best["score"] = round(best_score, 3)
            return best
        self.misses += 1
        return None

    def add(self, qvec, query, answer, sources):
        self.items.append({"vec": qvec, "query": query, "answer": answer, "sources": sources})
        if len(self.items) > self.max_size:
            self.items.pop(0)

    def all_items(self) -> list[dict]:
        return list(self.items)

    def clear(self):
        self.items.clear()
        self.hits = self.misses = 0

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"backend": self.backend, "hits": self.hits, "misses": self.misses, "size": len(self.items),
                "hit_rate": round(self.hits / total, 3) if total else 0.0}


class RedisSemanticCache:
    """Redis 实现。

    每条缓存是一个 Hash：{prefix}:e:{key} -> {vec: float32 字节, query, answer, sources(JSON), created}
    向量索引建在这些 Hash 的 vec 字段上（HNSW + 余弦距离）。
    另外用一个有序集合记录所有缓存的写入时间，用来淘汰最旧的条目。
    如果 Redis 版本没有查询引擎（FT.CREATE 不可用），自动退回到把向量取回来在本地算相似度。
    """

    backend = "redis"

    def __init__(self, threshold: float | None = None, max_size: int = 300, prefix: str = "rag:cache",
                 dim: int | None = None, url: str | None = None):
        self.threshold = settings.cache_threshold if threshold is None else threshold
        self.max_size = max_size
        self.dim = dim or settings.embed_dim
        self.entry_prefix = f"{prefix}:e:"       # 缓存条目（会建向量索引）
        self.index_name = f"{prefix}:idx"
        self.keys_zset = f"{prefix}:keys"        # 所有条目的写入时间（不建索引）
        self.stats_key = f"{prefix}:stats"       # 命中 / 未命中计数（不建索引）
        self.client = redis.Redis.from_url(url or settings.redis_url, decode_responses=False)
        self.server_search = True                # Redis 是否支持服务端向量检索
        self._ready = False
        self._warned = False

    # ---------- 连接与初始化 ----------
    def ping(self):
        """启动时检查：Redis 能连上，并且向量索引已就绪。连不上时抛出带解决提示的错误。"""
        self.client.ping()
        self._ensure_index()

    def _ensure_index(self):
        if self._ready:
            return
        try:
            self.client.execute_command(
                "FT.CREATE", self.index_name, "ON", "HASH", "PREFIX", "1", self.entry_prefix,
                "SCHEMA", "vec", "VECTOR", "HNSW", "6", "TYPE", "FLOAT32", "DIM", str(self.dim), "DISTANCE_METRIC", "COSINE",
            )
        except redis.ResponseError as exc:
            message = str(exc).lower()
            if "unknown command" in message or "no such command" in message or "unknown subcommand" in message:
                self.server_search = False   # 没有 Redis Stack / Redis 8：退回本地计算相似度
            elif "already exists" not in message and "index already exists" not in message:
                raise
        self._ready = True

    def _warn(self, exc: Exception):
        if not self._warned:
            self._warned = True
            print(f"[缓存] Redis 不可用，本次按缓存未命中处理：{exc!r}\n      {STORE_HINT}", flush=True)

    def _count(self, field: str):
        try:
            self.client.hincrby(self.stats_key, field, 1)
        except redis.RedisError as exc:
            self._warn(exc)

    # ---------- 查找 ----------
    def lookup(self, qvec: np.ndarray) -> dict | None:
        try:
            self._ensure_index()
            best = self._nearest(qvec)
        except redis.RedisError as exc:
            self._warn(exc)
            best = None
        if best is not None and best["score"] >= self.threshold:
            self._count("hits")
            return {**best["item"], "score": round(best["score"], 3)}
        self._count("misses")
        return None

    def _nearest(self, qvec: np.ndarray) -> dict | None:
        """和 qvec 最像的一条历史问题：{"score": 余弦相似度, "item": {...}}。没有缓存时返回 None。"""
        vec = np.asarray(qvec, dtype=np.float32)
        if self.server_search:
            query = Query("*=>[KNN 1 @vec $vec AS dist]").sort_by("dist").return_fields("dist").dialect(2)
            docs = self.client.ft(self.index_name).search(query, query_params={"vec": vec.tobytes()}).docs
            if not docs:
                return None
            dist = float(_text(docs[0]["dist"]))   # 余弦距离 = 1 - 余弦相似度
            key = _text(docs[0].id)
            item = self._load(key)
            return {"score": 1.0 - dist, "item": item} if item else None
        # 退回本地计算：把所有缓存的向量取回来逐个算
        best, best_score = None, -1.0
        for key in self.client.zrange(self.keys_zset, 0, -1):
            raw = self.client.hget(key, "vec")
            if not raw or len(raw) != self.dim * 4:
                continue
            s = float(np.dot(np.frombuffer(raw, dtype=np.float32), vec))
            if s > best_score:
                best, best_score = key, s
        if best is None:
            return None
        item = self._load(best)
        return {"score": best_score, "item": item} if item else None

    def _load(self, key) -> dict | None:
        values = self.client.hmget(key, "query", "answer", "sources")
        if not values or values[0] is None:
            return None
        return {"query": values[0].decode("utf-8"), "answer": values[1].decode("utf-8"),
                "sources": json.loads(values[2].decode("utf-8"))}

    # ---------- 写入 ----------
    def add(self, qvec, query, answer, sources):
        try:
            self._ensure_index()
            key = self.entry_prefix + hashlib.md5(query.encode("utf-8")).hexdigest()
            pipe = self.client.pipeline()
            pipe.hset(key, mapping={
                "vec": np.asarray(qvec, dtype=np.float32).tobytes(),
                "query": query, "answer": answer,
                "sources": json.dumps(sources, ensure_ascii=False),
                "created": str(time.time()),
            })
            pipe.expire(key, settings.cache_ttl)
            pipe.zadd(self.keys_zset, {key: time.time()})
            pipe.execute()
            self._evict()
        except redis.RedisError as exc:
            self._warn(exc)

    def _evict(self):
        """缓存条数超过上限时，删掉最早写入的；顺手清掉已经过期、但还留在有序集合里的记录。"""
        keys = self.client.zrange(self.keys_zset, 0, -1)   # 按写入时间从旧到新
        pipe = self.client.pipeline()
        live = []
        for key in keys:
            if self.client.exists(key):
                live.append(key)
            else:
                pipe.zrem(self.keys_zset, key)
        for key in live[: max(0, len(live) - self.max_size)]:
            pipe.delete(key)
            pipe.zrem(self.keys_zset, key)
        pipe.execute()

    # ---------- 统计 ----------
    def all_items(self) -> list[dict]:
        out = []
        for key in self.client.zrange(self.keys_zset, 0, -1):
            values = self.client.hmget(key, "vec", "query", "sources")
            if values and values[0] is not None and len(values[0]) == self.dim * 4:
                out.append({"vec": np.frombuffer(values[0], dtype=np.float32), "query": values[1].decode("utf-8"),
                            "sources": json.loads(values[2].decode("utf-8"))})
        return out

    def clear(self):
        """清空缓存条目和命中计数（评测脚本每次开始前调用，保证结果可复现）。只删除本缓存自己的键。"""
        keys = list(self.client.scan_iter(match=self.entry_prefix + "*")) + [self.keys_zset, self.stats_key]
        if keys:
            self.client.delete(*keys)

    def stats(self) -> dict:
        try:
            counters = {k.decode(): int(v) for k, v in self.client.hgetall(self.stats_key).items()}
            size = sum(1 for key in self.client.zrange(self.keys_zset, 0, -1) if self.client.exists(key))
        except redis.RedisError as exc:
            self._warn(exc)
            counters, size = {}, 0
        hits, misses = counters.get("hits", 0), counters.get("misses", 0)
        total = hits + misses
        return {"backend": self.backend, "hits": hits, "misses": misses, "size": size,
                "hit_rate": round(hits / total, 3) if total else 0.0}


def make_cache() -> "MemorySemanticCache | RedisSemanticCache":
    if settings.cache_backend == "redis":
        return RedisSemanticCache()
    return MemorySemanticCache(settings.cache_threshold)
