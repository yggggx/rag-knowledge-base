"""
按 app/prices.json 的单价，把 token 用量折算成金额（元）。

设计上把「token 数」和「单价」分开：token 数是实测得到的，单价随时会变、换模型也会变。
所以评测报告以 token 数为准，金额只是按某一套单价的折算，方便直观感受。
"""
import json

from .config import PROJECT_DIR

PRICES_PATH = PROJECT_DIR / "app" / "prices.json"


def _prices() -> dict:
    data = json.loads(PRICES_PATH.read_text("utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def price_for(model: str) -> dict | None:
    """取某个模型的单价。先精确匹配，再不区分大小写匹配；都没有返回 None。"""
    prices = _prices()
    if model in prices:
        return prices[model]
    lower = {k.lower(): v for k, v in prices.items()}
    return lower.get(model.lower())


def cost_yuan(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """一次调用的金额。模型没有单价时返回 None。"""
    p = price_for(model)
    if p is None:
        return None
    return (prompt_tokens or 0) / 1e6 * p["input"] + (completion_tokens or 0) / 1e6 * p["output"]


def sum_calls(calls: list[dict], chat_model: str | None = None) -> dict | None:
    """把一组调用记录折算成金额。chat_model 不为空时，把所有对话类调用都按这个模型的单价算
    （用于「如果换成付费模型 X 要多少钱」这种估算）；向量 / 重排模型仍按各自的单价。
    有任何一个调用缺少 token 数或单价时，返回 None，避免给出偏低的数字。"""
    total, by_stage, unknown = 0.0, {}, []
    for c in calls:
        model = chat_model if (chat_model and c["kind"] == "chat") else c["model"]
        if c["total_tokens"] is None and c["kind"] != "rerank":  # rerank 接口不返回用量，按 0 token 计
            unknown.append(c["model"])
            continue
        fee = cost_yuan(model, c["prompt_tokens"], c["completion_tokens"])
        if fee is None:
            unknown.append(model)
            continue
        total += fee
        by_stage[c["stage"]] = round(by_stage.get(c["stage"], 0.0) + fee, 8)
    return {"yuan": round(total, 8), "by_stage": by_stage} if not unknown else None


def estimate(tokens: dict, chat_model: str) -> float | None:
    """已知某个阶段的输入 / 输出 token 数，按 chat_model 的单价估算金额。模型没有单价时返回 None。"""
    return cost_yuan(chat_model, tokens["prompt_tokens"], tokens["completion_tokens"])
