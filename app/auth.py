"""
接口鉴权：按 API Key 判断请求是否有权限调用。

规则：
  - .env 里没有配置 API_KEYS 时，鉴权关闭，所有接口都能直接调用（启动时会打印警告）。
  - 配置后，受保护的接口必须带请求头 X-API-Key（也支持 ?api_key=），且密钥在配置列表里。
  - 一串配置里可以有多个密钥，用英文逗号分隔，方便给不同的调用方发不同的密钥、单独吊销。

密钥只做相等比较，这里用 secrets.compare_digest 避免按字节比较带来的时间差。
"""
import secrets

from fastapi import Header, HTTPException, Request

from .config import settings


def api_keys() -> set[str]:
    return {k.strip() for k in settings.api_keys.split(",") if k.strip()}


def auth_enabled() -> bool:
    return bool(api_keys())


async def require_api_key(request: Request, x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
    """FastAPI 依赖：通过时返回调用方标识（密钥本身，用来限流和记账）；不通过时返回 401。"""
    keys = api_keys()
    if not keys:
        return "anonymous"   # 鉴权未启用
    key = x_api_key or request.query_params.get("api_key") or ""
    if any(secrets.compare_digest(key, k) for k in keys):
        return key
    raise HTTPException(401, "缺少或错误的 API Key。请在请求头里带上 X-API-Key", headers={"WWW-Authenticate": "ApiKey"})
