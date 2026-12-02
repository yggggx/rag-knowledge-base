"""
Token 成本评测。运行：python eval/eval_cost.py    （对话 / 向量 / 重排都用免费模型，跑这个脚本本身不花钱）

回答三个问题：
  1. 一次问答（缓存未命中）消耗多少 token，分别花在哪个阶段，首字延迟是多少
  2. 语义缓存的命中率：原样重复的问题 vs 换了说法的同一问题；以及不同相似度阈值下的命中率与误命中率
  3. 命中缓存后单次问答的 token 成本下降多少；如果换成付费模型，一次问答大约多少钱

做法：
  A. 冷启动：空缓存跑 30 题（多轮题带对话历史），每题记下各阶段 token 与首字延迟
  B. 原样重复：同一批发问再问一遍，看缓存命中多少、省了多少 token
  C. 换个说法：把单轮题改写成意思相同的另一种问法再问一遍。
     先只算相似度做阈值扫描（不生成答案，省调用），再按线上阈值完整跑一遍

产物：eval/cost_results.json、eval/cost_report.md。
改写后的问法缓存在 eval/paraphrases.json（首次运行时由模型生成，之后复用，保证多次评测用同一批问题）。
"""
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import cost, llm, usage  # noqa: E402
from app.config import settings  # noqa: E402
from app.index import make_index  # noqa: E402
from app.qa import QAService  # noqa: E402

HERE = Path(__file__).resolve().parent
PARA_PATH = HERE / "paraphrases.json"
THRESHOLDS = (0.80, 0.85, 0.90, 0.95, 0.98)
PAID_MODEL = "deepseek-ai/DeepSeek-V4-Flash"   # 「如果换成付费模型」的估算对象，单价见 app/prices.json
STAGES = (("rewrite", "查询改写"), ("query_embed", "问题向量化"), ("rerank", "重排"), ("answer", "生成答案"), ("summary", "对话摘要"))


async def run_one(qa: QAService, item: dict, question: str | None = None) -> dict:
    """完整跑一次问答，记下缓存是否命中、各阶段 token、首字延迟。"""
    q = question or item["question"]
    with usage.record() as rec:
        done, answer = None, ""
        async for ev in qa.run(q, item.get("history", []), ""):
            if ev["type"] == "delta":
                answer += ev["text"]
            elif ev["type"] == "done":
                done = ev
            elif ev["type"] == "error":
                raise RuntimeError(f"{item['id']}: {ev['message']}")
    return {
        "id": item["id"], "type": item["type"], "question": q, "cached": bool(done["cached"]),
        "cache_score": done.get("cache_score"), "first_token_ms": done["first_token_ms"], "total_ms": done["total_ms"],
        "total_tokens": rec.tokens()["total_tokens"], "stages": rec.by_stage(), "calls": rec.calls, "answer": answer,
    }


def summarize(rows: list[dict]) -> dict:
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else 0  # noqa: E731
    uncached = [r for r in rows if not r["cached"]]
    return {
        "n": len(rows), "hits": sum(r["cached"] for r in rows),
        "hit_rate": round(sum(r["cached"] for r in rows) / len(rows), 3) if rows else 0,
        "avg_total_tokens": mean([r["total_tokens"] for r in rows]),
        "avg_tokens_by_stage": {st: mean([r["stages"].get(st, {}).get("total_tokens", 0) for r in rows]) for st, _ in STAGES},
        "avg_first_token_ms": mean([r["first_token_ms"] for r in uncached]),
        "median_first_token_ms": statistics.median([r["first_token_ms"] for r in uncached]) if uncached else 0,
        "avg_total_ms": mean([r["total_ms"] for r in rows]),
    }


def paid_cost(rows: list[dict], chat_model: str = PAID_MODEL) -> float | None:
    """把这批问答里所有调用按付费模型单价折算（向量 / 重排仍按各自单价）。任何一笔算不出来就返回 None。"""
    calls = [c for r in rows for c in r["calls"]]
    res = cost.sum_calls(calls, chat_model=chat_model)
    return round(res["yuan"] / len(rows), 6) if res and rows else None


async def get_paraphrases(singles: list[dict]) -> dict:
    """单轮题的另一种问法。首次运行由模型生成并缓存，之后直接读文件。"""
    if PARA_PATH.exists():
        return json.loads(PARA_PATH.read_text("utf-8"))
    out = {}
    for it in singles:
        r = await llm.chat_json([{"role": "user", "content": (
            "把下面这个问题换一种说法：意思必须完全不变（原来的标准答案同样适用），但用词和句式尽量不同。\n"
            "只输出 JSON：{\"q\": \"改写后的问题\"}\n\n问题：" + it["question"])}], stage="paraphrase")
        out[it["id"]] = (r.get("q") or "").strip()
        print(f"  改写 {it['id']}：{out[it['id']]}", flush=True)
    PARA_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    return out


async def sweep(qa: QAService, singles: list[dict], paras: dict) -> list[dict]:
    """每个改写问法与缓存里所有问题的最高相似度，以及最相似的那条是不是同一道题。
    缓存条目按「改写后的检索式」区分；单轮题没有改写，检索式就是原问题本身。"""
    cache = qa.cache.all_items()   # [{"vec", "query", "sources"}]，Redis 和内存两种实现都支持
    mat = np.vstack([it["vec"] for it in cache])
    queries = [it["query"] for it in cache]
    rows = []
    for it in singles:
        v = await qa.index._query_vector(paras[it["id"]])
        sims = mat @ v
        j = int(np.argmax(sims))
        rows.append({"id": it["id"], "paraphrase": paras[it["id"]], "best_score": round(float(sims[j]), 4),
                     "same_question": queries[j] == it["question"]})
    return rows


def threshold_table(rows: list[dict]) -> list[dict]:
    table = []
    for t in THRESHOLDS:
        hit = [r for r in rows if r["best_score"] >= t]
        false = [r for r in hit if not r["same_question"]]
        table.append({"threshold": t, "hits": len(hit), "hit_rate": round(len(hit) / len(rows), 3) if rows else 0,
                      "false_hits": len(false), "false_ids": [r["id"] for r in false]})
    return table


async def main():
    if not settings.has_key:
        raise SystemExit("先在 .env 配置 API key")
    index = make_index()
    if not index.load():
        raise SystemExit("还没有索引，先运行 python ingest.py")
    items = json.loads((HERE / "qa_set.json").read_text("utf-8"))
    singles = [it for it in items if it["type"] == "single"]
    qa = QAService(index)
    if hasattr(qa.cache, "ping"):
        qa.cache.ping()
    # 每次评测都从空缓存开始，结果才可复现（Redis 里残留的旧缓存会影响命中率）
    if hasattr(qa.cache, "clear"):
        qa.cache.clear()
    t0 = time.perf_counter()
    print(f"对话模型 {settings.chat_model}，向量 {settings.embed_model}，重排 {settings.rerank_model}，"
          f"缓存阈值 {settings.cache_threshold}（{qa.cache.backend}）\n")

    print("[A] 冷启动：空缓存跑全部题目")
    cold = []
    for it in items:
        r = await run_one(qa, it)
        cold.append(r)
        print(f"  {it['id']} {'命中' if r['cached'] else '未命中'}  {r['total_tokens']:>5} tokens  首字 {r['first_token_ms']:>5} ms  {it['question'][:30]}", flush=True)

    print("\n[B] 原样重复：同一批问题再问一遍")
    repeat = []
    for it in items:
        r = await run_one(qa, it)
        repeat.append(r)
    print(f"  命中 {sum(r['cached'] for r in repeat)}/{len(repeat)}")

    print("\n[C] 换个说法")
    paras = await get_paraphrases(singles)
    sweep_rows = await sweep(qa, singles, paras)
    table = threshold_table(sweep_rows)
    for t in table:
        print(f"  阈值 {t['threshold']:.2f}：命中 {t['hits']}/{len(sweep_rows)}（{(t['hit_rate']):.0%}），其中误命中 {t['false_hits']} 条 {t['false_ids'] or ''}")
    para = []
    for it in singles:
        r = await run_one(qa, it, paras[it["id"]])
        para.append(r)
    print(f"  按线上阈值 {settings.cache_threshold} 完整跑一遍：命中 {sum(r['cached'] for r in para)}/{len(para)}")

    s_cold, s_rep, s_para = summarize(cold), summarize(repeat), summarize(para)
    s_cold_single = summarize([r for r in cold if r["type"] == "single"])
    result = {
        "models": {"chat": settings.chat_model, "embed": settings.embed_model, "rerank": settings.rerank_model},
        "storage": {"index": type(index).__name__, "cache": qa.cache.backend},
        "cache_threshold": settings.cache_threshold, "paid_model_for_estimate": PAID_MODEL,
        "cold": s_cold, "cold_single": s_cold_single, "exact_repeat": s_rep, "paraphrase": s_para,
        "savings": {
            "exact_repeat_token_reduction": round(1 - s_rep["avg_total_tokens"] / s_cold["avg_total_tokens"], 3) if s_cold["avg_total_tokens"] else None,
            "paraphrase_token_reduction": round(1 - s_para["avg_total_tokens"] / s_cold_single["avg_total_tokens"], 3) if s_cold_single["avg_total_tokens"] else None,
        },
        "paid_estimate_yuan_per_qa": {
            "cold": paid_cost(cold), "exact_repeat": paid_cost(repeat), "paraphrase": paid_cost(para),
            "actual_model_cold": paid_cost(cold, chat_model=settings.chat_model),
        },
        "threshold_sweep": {"threshold": settings.cache_threshold, "table": table, "rows": sweep_rows},
        "rows": {"cold": cold, "exact_repeat": repeat, "paraphrase": para},
        "elapsed_s": int(time.perf_counter() - t0),
    }
    (HERE / "cost_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    (HERE / "cost_report.md").write_text(render(result), "utf-8")
    print("\n========== 汇总 ==========")
    print(f"  未命中时一次问答平均 {s_cold['avg_total_tokens']:.0f} tokens，首字延迟平均 {s_cold['avg_first_token_ms']:.0f} ms（中位数 {s_cold['median_first_token_ms']:.0f} ms）")
    print(f"  原样重复：命中率 {s_rep['hit_rate']:.0%}，token 下降 {result['savings']['exact_repeat_token_reduction']:.0%}")
    print(f"  换个说法：命中率 {s_para['hit_rate']:.0%}，token 下降 {result['savings']['paraphrase_token_reduction']:.0%}")
    pe = result["paid_estimate_yuan_per_qa"]
    print(f"  若换成 {PAID_MODEL}：未命中约 ¥{pe['cold']} / 次，命中约 ¥{pe['exact_repeat']} / 次")
    print(f"报告：{HERE / 'cost_report.md'}   用时 {result['elapsed_s']}s")


def render(r: dict) -> str:
    c, rs, p, cs = r["cold"], r["exact_repeat"], r["paraphrase"], r["cold_single"]
    sv, pe, sw = r["savings"], r["paid_estimate_yuan_per_qa"], r["threshold_sweep"]
    L = ["# RAG Token 成本评测报告", "",
         f"- 对话模型 `{r['models']['chat']}`，向量 `{r['models']['embed']}`，重排 `{r['models']['rerank']}`；语义缓存阈值 {r['cache_threshold']}",
         f"- 存储后端：向量索引 `{r.get('storage', {}).get('index', '未记录')}`，语义缓存 `{r.get('storage', {}).get('cache', '未记录')}`",
         f"- 题目：qa_set.json 的 {c['n']} 题（单轮 {cs['n']} 题，多轮 {c['n'] - cs['n']} 题）；用时 {r['elapsed_s']}s",
         "- 金额按 `app/prices.json` 的单价折算；token 数是实测值，金额只是折算", "",
         "## 1. 一次问答的 token 消耗（缓存未命中）", "",
         "| 阶段 | 平均 token | 占比 |", "|---|---|---|"]
    for st, cn in STAGES:
        t = c["avg_tokens_by_stage"][st]
        L.append(f"| {cn} | {t:.0f} | {t / c['avg_total_tokens']:.0%} |" if c["avg_total_tokens"] else f"| {cn} | 0 | 0% |")
    L += [f"| **合计** | **{c['avg_total_tokens']:.0f}** | 100% |", "",
          f"- 首字延迟（SSE 第一个字）：平均 {c['avg_first_token_ms']:.0f} ms，中位数 {c['median_first_token_ms']:.0f} ms（{c['n']} 次未命中）",
          f"- 整次问答耗时：平均 {c['avg_total_ms']:.0f} ms",
          f"- 单轮题平均 {cs['avg_total_tokens']:.0f} tokens（没有查询改写，摘要仍然会生成）", "",
          "## 2. 语义缓存命中率", "",
          "| 场景 | 命中 / 总数 | 命中率 | 平均 token | 节省的 token |", "|---|---|---|---|---|",
          f"| 原样重复同一问题 | {rs['hits']} / {rs['n']} | {rs['hit_rate']:.0%} | {rs['avg_total_tokens']:.0f} | {sv['exact_repeat_token_reduction']:.0%} |",
          f"| 换一种说法问同一问题 | {p['hits']} / {p['n']} | {p['hit_rate']:.0%} | {p['avg_total_tokens']:.0f} | {sv['paraphrase_token_reduction']:.0%} |", "",
          "缓存命中时跳过检索、生成答案和更新摘要，只保留问题向量化，所以 token 接近 0。", "",
          "### 阈值扫描（换一种说法的问题）", "",
          "把每个改写问法和缓存里的问题算相似度，看最相似的那条在各个阈值下是否会被当成同一个问题，以及它是不是真的同一道题。", "",
          "| 阈值 | 命中率 | 误命中（不同题被当成同一题） |", "|---|---|---|"]
    for t in sw["table"]:
        L.append(f"| {t['threshold']:.2f} | {t['hit_rate']:.0%} | {t['false_hits']} 条{('：' + '、'.join(t['false_ids'])) if t['false_ids'] else ''} |")
    L += ["", "误命中的代价是直接返回另一道题的答案，所以阈值宁可偏高。"]
    edge = [f"{x['id']}（{x['best_score']:.4f}）" for x in sorted(sw["rows"], key=lambda x: x["best_score"])
            if abs(x["best_score"] - r["cache_threshold"]) <= 0.005]
    if edge:
        L += ["", f"压线的条目（与阈值 {r['cache_threshold']} 相差不到 0.005）：{'、'.join(edge)}。"
              "同一段文本两次请求得到的向量会有极小的数值差异，这些条目重复评测时可能一次命中、一次不命中。"]
    L += ["",
          "## 3. 金额折算", "",
          f"当前模型 `{r['models']['chat']}` 是免费模型，实际花费为 0。若换成 `{r['paid_model_for_estimate']}`：", "",
          "| 场景 | 每次问答约 |", "|---|---|"]
    for k, cn in (("cold", "缓存未命中"), ("exact_repeat", "缓存命中"), ("paraphrase", "换一种说法（按实际命中情况）")):
        L.append(f"| {cn} | ¥{pe[k]} |" if pe.get(k) is not None else f"| {cn} | 无法折算（有调用缺少用量或单价） |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    asyncio.run(main())
