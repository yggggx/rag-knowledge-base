"""
限流：固定窗口计数，按「接口 + 调用方」每分钟最多 N 次。

计数存在 Redis 里（key 过期时间 60 秒），多个服务实例共享同一份计数；
没有配置 Redis 时退回到进程内存里的计数（单实例够用）。
超限时不处理请求，直接返回 429，并在 Retry-After 里告诉客户端多少秒后可以重试。
"""
import hashlib
import time

from fastapi import HTTPException, Request

from .config import settings

WINDOW = 60


class RateLimiter:
    def __init__(self, redis_url: str | None = None):
        self.client = None
        if settings.cache_backend == "redis" or redis_url:
            try:
                import redis

                self.client = redis.Redis.from_url(redis_url or settings.redis_url, decode_responses=True)
                self.client.ping()
            except Exception:  # noqa: BLE001  Redis 不可用时退回内存计数，不影响主流程
                self.client = None
        self._memory: dict[str, list] = {}   # key -> [窗口起点, 次数]

    @staticmethod
    def _client_id(caller: str, request) -> str:
        """调用方标识：有密钥就用密钥的哈希（不把密钥本身写进 Redis），否则用来源 IP。"""
        ident = caller if caller and caller != "anonymous" else (request.client.host if request.client else "unknown")
        return hashlib.sha1(ident.encode("utf-8")).hexdigest()[:12]

    def check(self, name: str, caller: str, request, limit: int) -> None:
        """超过 limit 次时抛出 429。"""
        if limit <= 0:
            return
        key = f"rag:rl:{name}:{self._client_id(caller, request)}"
        retry_after = 0
        if self.client is not None:
            try:
                count = self.client.incr(key)
                if count == 1:
                    self.client.expire(key, WINDOW)
                if count > limit:
                    retry_after = max(1, int(self.client.ttl(key) or WINDOW))
            except Exception:  # noqa: BLE001
                return   # Redis 出错时不因为限流把请求拒掉
        else:
            now = time.time()
            start, count = self._memory.get(key, [now, 0])
            if now - start >= WINDOW:
                start, count = now, 0
            count += 1
            self._memory[key] = [start, count]
            if count > limit:
                retry_after = max(1, int(WINDOW - (now - start)))
        if retry_after:
            raise HTTPException(429, f"请求过于频繁：{name} 每分钟最多 {limit} 次", headers={"Retry-After": str(retry_after)})


limiter = RateLimiter()


def rate_limit(name: str, limit: int):
    """FastAPI 依赖的工厂：先鉴权（拿到调用方标识），再按调用方计数。"""
    from fastapi import Depends

    from .auth import require_api_key

    async def dependency(request: Request, caller: str = Depends(require_api_key)):
        limiter.check(name, caller, request, limit)

    return dependency
