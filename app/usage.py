"""
Token 用量记录。llm.py 里每次调用模型都会记一笔：阶段、模型、输入 / 输出 token、耗时。

两种用法：
  1. 全局累计：进程启动后所有调用都累加到 session（网页 /api/stats 里能看到）
  2. 局部统计：`with usage.record() as rec:` 包住一段逻辑，rec 里只有这段逻辑产生的调用。
     评测脚本用它把一次问答的成本拆到各个阶段（查询改写 / 检索 / 生成 / 摘要）。
"""
import time
from contextlib import contextmanager
from contextvars import ContextVar

_current: ContextVar = ContextVar("usage_recorders", default=())   # 栈：所有正在生效的 recorder，嵌套时每一层都收得到


class UsageRecorder:
    def __init__(self):
        self.calls: list[dict] = []

    def add(self, entry: dict):
        self.calls.append(entry)

    def tokens(self, stage: str | None = None) -> dict:
        """某个阶段（None = 全部阶段）的 token 合计。"""
        calls = [c for c in self.calls if stage is None or c["stage"] == stage]
        s = lambda k: sum(c[k] or 0 for c in calls)  # noqa: E731
        return {"calls": len(calls), "prompt_tokens": s("prompt_tokens"),
                "completion_tokens": s("completion_tokens"), "total_tokens": s("total_tokens")}

    def by_stage(self) -> dict:
        return {st: self.tokens(st) for st in sorted({c["stage"] for c in self.calls})}

    def cost_yuan(self, model_for_free: str | None = None) -> dict | None:
        """按 app/prices.json 的单价折算成金额。返回 {"yuan": 总额, "by_stage": {...}}；有模型查不到单价时返回 None。"""
        from . import cost

        return cost.sum_calls(self.calls, model_for_free)


# 进程级累计
session = UsageRecorder()


@contextmanager
def record():
    """局部统计。在协程内部使用（同一个 asyncio task 里生效）。可以嵌套：里层的调用同时记进外层的 recorder。"""
    rec = UsageRecorder()
    token = _current.set(_current.get() + (rec,))
    try:
        yield rec
    finally:
        _current.reset(token)


def log(stage: str, kind: str, model: str, used: dict | None, t0: float, **extra):
    """记一笔。usage 是接口返回的 usage 字段；没有（比如 rerank 不返回用量）就记 None。"""
    u = used or {}
    entry = {
        "stage": stage or "other", "kind": kind, "model": model, "ms": int((time.perf_counter() - t0) * 1000),
        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
        "total_tokens": u.get("total_tokens"), **extra,
    }
    for rec in _current.get():
        rec.add(entry)
    session.add(entry)
