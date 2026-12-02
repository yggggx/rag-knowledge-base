"""
Langfuse 链路追踪（可选功能）。

在 .env 里填上 LANGFUSE_PUBLIC_KEY 和 LANGFUSE_SECRET_KEY 后，每次对话会在 Langfuse 里形成一条三层结构：
    对话（trace） → 节点 / 阶段（span） → 模型调用（generation，带 token 用量和耗时）
没有填密钥时，这里所有东西都是空操作，不会建立任何网络连接。

设计原则：追踪永远不能拖垮主流程。任何与 Langfuse 相关的异常都只打印一次警告，然后当作没开追踪继续。
"""
import json
import threading

from .config import settings

_lock = threading.Lock()
_client = None
_warned = set()


def enabled() -> bool:
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


def client():
    """延迟创建 Langfuse 客户端（第一次用到时才导入 SDK、建立连接）。"""
    global _client
    with _lock:
        if _client is None:
            from langfuse import Langfuse

            _client = Langfuse(public_key=settings.langfuse_public_key, secret_key=settings.langfuse_secret_key,
                               host=settings.langfuse_host, tracing_enabled=True, flush_at=20)
    return _client


def flush():
    if _client is not None:
        try:
            _client.flush()
        except Exception as exc:  # noqa: BLE001
            _warn(exc)


def _warn(exc: Exception):
    key = f"{type(exc).__name__}: {str(exc)[:120]}"
    if key not in _warned:
        _warned.add(key)
        print(f"[Langfuse] 追踪出错（已忽略，不影响主流程）：{key}", flush=True)


def _safe(value, limit: int = 60000):
    """保证交给 Langfuse 的内容是可 JSON 序列化的（numpy 数组等转成字符串），并限制长度。"""
    if value is None:
        return None
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)[:limit]
    if len(text) <= limit:
        return json.loads(text)
    return text[:limit] + "...(已截断)"


def _usage(used: dict | None) -> dict | None:
    if not used or used.get("total_tokens") is None:
        return None
    return {"input": used.get("prompt_tokens") or 0, "output": used.get("completion_tokens") or 0,
            "total": used.get("total_tokens") or 0}


class Observation:
    """一层记录。用法：
        with tracing.observation("router", "agent", input=text) as obs:
            ...
            obs.finish(output=result, metadata={...})
    """

    def __init__(self, name: str, as_type: str = "span", input=None, model: str | None = None, metadata=None):
        self.cm = None
        self.obs = None
        self.name = name
        if enabled():
            try:
                self.cm = client().start_as_current_observation(name=name, as_type=as_type, input=_safe(input), model=model,
                                                                metadata=_safe(metadata))
                self.obs = self.cm.__enter__()
            except Exception as exc:  # noqa: BLE001
                self.cm = None
                _warn(exc)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.cm is not None:
            try:
                self.cm.__exit__(exc_type, exc, tb)
            except Exception as err:  # noqa: BLE001
                _warn(err)
        return False   # 不吞掉主流程的异常

    def finish(self, output=None, used: dict | None = None, **kwargs):
        if self.obs is not None:
            try:
                self.obs.update(output=_safe(output), usage_details=_usage(used), **kwargs)
            except Exception as exc:  # noqa: BLE001
                _warn(exc)

    @property
    def trace_id(self) -> str | None:
        if not enabled():
            return None
        try:
            return client().get_current_trace_id()
        except Exception as exc:  # noqa: BLE001
            _warn(exc)
            return None

    @property
    def url(self) -> str | None:
        """Langfuse 里这条追踪的网页地址。必须在 with 块内部读取（依赖「当前追踪」这个上下文）。"""
        if not enabled():
            return None
        try:
            return client().get_trace_url()
        except Exception as exc:  # noqa: BLE001
            _warn(exc)
            return None


def observation(name: str, as_type: str = "span", input=None, model: str | None = None, metadata=None) -> Observation:
    return Observation(name, as_type, input, model, metadata)
