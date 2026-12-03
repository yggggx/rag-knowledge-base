"""
RAG 评测。运行：python eval/eval_rag.py   （约 5～10 分钟，全部走免费模型）

指标：
  Hit Rate@5   前 5 条结果里有没有标准答案所在的章节
  MRR@5        标准答案排在第几位（排名的倒数取平均）
  关键点覆盖   参考答案的关键点有多少出现在回答里
  答案准确率   大模型当裁判给回答打分：正确 1 分 / 部分正确 0.5 分 / 错误 0 分

三组对比（这就是面试里「量化迭代收益」的素材）：
  A. 检索消融：只用 BM25 / 只用向量 / 双路不重排 / 双路+重排
  B. 多轮改写：不改写 / 只用最近几轮改写 / 摘要 + 最近几轮改写
  C. 完整链路下的答案准确率

产物：eval/results.json、eval/report.md
"""
import asyncio
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.index import make_index  # noqa: E402
from app.qa import QAService, build_answer_messages  # noqa: E402

HERE = Path(__file__).parent
MODES = ("bm25", "vector", "hybrid", "full")
JUDGE_PROMPT = (
    "你是评审。根据「参考答案」判断「系统回答」是否正确回答了「用户问题」。\n"
    "评分标准：correct = 关键结论都对；partial = 部分正确或有遗漏；wrong = 答错、答非所问或没回答。"
    "系统回答更详细不算错；措辞不同不算错。\n"
    "只输出 JSON：{{\"verdict\": \"correct|partial|wrong\", \"reason\": \"一句话\"}}\n\n"
    "用户问题：{q}\n\n参考答案：{ref}\n\n系统回答：{ans}"
)


async def retrieve_safe(index, query: str, mode: str, tries: int = 3):
    """检索失败多半是模型接口抽风（向量化或重排），重试几次再放弃，别让 80 题白跑。"""
    last = None
    for i in range(tries):
        try:
            return await index.retrieve(query, mode=mode)
        except llm.LLMError as exc:
            last = exc
            print(f"    检索重试 {i + 1}/{tries}：{str(exc)[:60]}", flush=True)
            await asyncio.sleep(2 * (i + 1))
    raise last


def hit_metrics(hits: list[dict], gold: dict) -> dict:
    """命中判断分两级：章节级（父块标题完全一致）和文档级（同一篇文档）。"""
    section_rank = next((i for i, h in enumerate(hits, 1) if h["title"] == gold["title"]), 0)
    doc_rank = next((i for i, h in enumerate(hits, 1) if h["doc_id"] == gold["doc_id"] or h["pid"] == gold["pid"]), 0)
    return {"section_hit": section_rank > 0, "doc_hit": doc_rank > 0,
            "mrr_section": 1.0 / section_rank if section_rank else 0.0, "mrr_doc": 1.0 / doc_rank if doc_rank else 0.0}


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    a = answer.lower()
    return sum(1 for k in keywords if k.lower() in a) / len(keywords)


async def judge(q: str, ref: str, ans: str) -> dict:
    try:
        r = await llm.chat_json([{"role": "user", "content": JUDGE_PROMPT.format(q=q, ref=ref, ans=ans[:1500])}],
                                model=settings.eval_model)
        v = str(r.get("verdict", "")).lower()
        score = {"correct": 1.0, "partial": 0.5}.get(v, 0.0)
        return {"verdict": v or "wrong", "score": score, "reason": r.get("reason", "")}
    except llm.LLMError:
        return {"verdict": "error", "score": 0.0, "reason": "裁判调用失败"}


async def answer(question: str, hits: list[dict], qa: QAService, query: str = "") -> str:
    context, _ = qa._build_context(hits)
    messages = build_answer_messages(question, query, context)
    return await llm.chat_text(messages)


def avg(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else 0.0


async def main():
    if not settings.has_key:
        raise SystemExit("先在 .env 配置 API key")
    index = make_index()
    if not index.load():
        raise SystemExit("还没有索引，先运行 python ingest.py")
    items = json.loads((HERE / "qa_set.json").read_text("utf-8"))
    qa = QAService(index)
    t0 = time.perf_counter()

    # ---------- A. 检索消融（单轮题）----------
    singles = [it for it in items if it["type"] == "single"]
    abl = {}
    for mode in MODES:
        ms, lat = [], []
        for it in singles:
            t = time.perf_counter()
            hits, _ = await retrieve_safe(index, it["question"], mode)
            lat.append(time.perf_counter() - t)
            ms.append(hit_metrics(hits, it["gold"]))
        abl[mode] = {"n": len(ms), "section_hit@5": avg(m["section_hit"] for m in ms), "doc_hit@5": avg(m["doc_hit"] for m in ms),
                     "mrr_section@5": avg(m["mrr_section"] for m in ms), "mrr_doc@5": avg(m["mrr_doc"] for m in ms),
                     "latency_ms": int(1000 * sum(lat) / len(lat))}
        print(f"  [A] {mode:7s} 章节 Hit@5 {abl[mode]['section_hit@5']:.1%}  MRR@5 {abl[mode]['mrr_section@5']:.3f}  平均 {abl[mode]['latency_ms']} ms")

    # ---------- B. 多轮改写 ----------
    multis = [it for it in items if it["type"] == "multi"]
    rewrite = {}
    for cond in ("raw", "rewrite", "summary+rewrite"):
        ms, queries = [], []
        for it in multis:
            if cond == "raw":
                q = it["question"]
            elif cond == "rewrite":
                q = await qa.rewrite_query(it["question"], it["history"], "", use_summary=False)
            else:
                summ = await qa._make_summary([], it["history"][0]["content"], it["history"][1]["content"], "")
                q = await qa.rewrite_query(it["question"], it["history"], summ)
            hits, _ = await retrieve_safe(index, q, "full")
            ms.append(hit_metrics(hits, it["gold"]))
            queries.append({"id": it["id"], "query": q})
        rewrite[cond] = {"n": len(ms), "section_hit@5": avg(m["section_hit"] for m in ms), "doc_hit@5": avg(m["doc_hit"] for m in ms),
                         "mrr_section@5": avg(m["mrr_section"] for m in ms), "queries": queries}
        print(f"  [B] {cond:16s} 章节 Hit@5 {rewrite[cond]['section_hit@5']:.1%}  文档 Hit@5 {rewrite[cond]['doc_hit@5']:.1%}")

    # ---------- C. 答案准确率（完整链路 + 摘要改写）----------
    rows = []
    part_file = HERE / "results_partial.json"
    for n, it in enumerate(items, 1):
        if it["type"] == "multi":
            summ = await qa._make_summary([], it["history"][0]["content"], it["history"][1]["content"], "")
            q = await qa.rewrite_query(it["question"], it["history"], summ)
        else:
            q = it["question"]
        t = time.perf_counter()
        hits, _ = await retrieve_safe(index, q, "full")
        hm = hit_metrics(hits, it["gold"])
        ans = await answer(it["question"], hits, qa, query=q)
        cov = keyword_coverage(ans, it["keywords"])
        jd = await judge(it["question"], it["answer"], ans)
        rows.append({"id": it["id"], "type": it["type"], "repo": it.get("repo", "fastapi/fastapi"),
                     "question": it["question"], "query": q, "answer": ans,
                     "ref": it["answer"], "hit": hm["section_hit"], "doc_hit": hm["doc_hit"],
                     "mrr": hm["mrr_section"], "coverage": round(cov, 3), "judge": jd,
                     "elapsed_ms": int(1000 * (time.perf_counter() - t)),
                     "top_titles": [h["title"] for h in hits[:3]], "gold_title": it["gold"]["title"]})
        flag = "✓" if jd["score"] == 1.0 else ("~" if jd["score"] == 0.5 else "✗")
        print(f"  [C] {n}/{len(items)} {it['id']} {flag} 命中{'是' if hm['section_hit'] else '否'} 关键点 {cov:.2f}  {it['question'][:34]}", flush=True)
        if n % 10 == 0:  # 断点：跑到一半挂了不用从头再来
            part_file.write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")

    correct = sum(1 for r in rows if r["judge"]["score"] == 1.0)
    per_repo: dict[str, dict] = {}
    for r in rows:
        b = per_repo.setdefault(r["repo"], {"n": 0, "score": 0.0, "hit": 0, "correct": 0})
        b["n"] += 1
        b["score"] += r["judge"]["score"]
        b["hit"] += 1 if r["hit"] else 0
        b["correct"] += 1 if r["judge"]["score"] == 1.0 else 0
    per_repo = {k: {"n": v["n"], "accuracy": round(v["score"] / v["n"], 3), "hit@5": round(v["hit"] / v["n"], 3),
                    "fully_correct": round(v["correct"] / v["n"], 3)} for k, v in sorted(per_repo.items())}
    errs = sum(1 for r in rows if r["judge"]["verdict"] == "error")
    summary = {
        "n": len(rows), "n_single": len(singles), "n_multi": len(multis), "n_judge_error": errs,
        "accuracy": round(sum(r["judge"]["score"] for r in rows) / len(rows), 3),
        "fully_correct_rate": round(correct / len(rows), 3),
        "keyword_coverage": avg(r["coverage"] for r in rows),
        "section_hit@5": avg(r["hit"] for r in rows),
        "mrr@5": avg(r["mrr"] for r in rows),
        "doc_hit@5": avg(r["doc_hit"] for r in rows),
        "latency_ms_median": int(sorted(r["elapsed_ms"] for r in rows)[len(rows) // 2]),
        "per_repo": per_repo,
        "latency": {"first_token_ms": None},
    }
    print(f"  [C] 答案准确率 {summary['accuracy']:.1%}（完全正确 {correct}/{len(rows)}，裁判失败 {errs}），"
          f"关键点覆盖 {summary['keyword_coverage']:.1%}，章节命中 {summary['section_hit@5']:.1%}", flush=True)

    corpus = index.stats()
    if hasattr(index, "table_counts"):
        corpus["tables"] = index.table_counts()
    results = {"model": settings.chat_model, "corpus": corpus, "ablation": abl, "rewrite": rewrite,
               "answers": rows, "summary": summary, "elapsed_s": int(time.perf_counter() - t0)}
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    (HERE / "report.md").write_text(render_report(results), "utf-8")
    print(f"\n完成，用时 {results['elapsed_s']}s。报告：{HERE / 'report.md'}")


def render_report(r: dict) -> str:
    pct = lambda x: f"{x:.1%}"  # noqa: E731
    a, b, s = r["ablation"], r["rewrite"], r["summary"]
    c = r["corpus"]
    kinds = c.get("docs_by_kind", {})
    lines = ["# RAG 评测报告", "",
             f"语料：{c['docs']} 篇（文档 {kinds.get('doc', 0)} / issue {kinds.get('issue', 0)}）"
             f" / {c['parents']} 父块 / {c['children']} 子块；对话模型 `{r['model']}`；评测题 {s['n']} 道"
             f"（单轮 {s['n_single']} / 多轮 {s['n_multi']}）；总耗时 {r['elapsed_s']}s", "",
             "## A. 检索消融（单轮题，章节级命中）", "", "| 模式 | Hit Rate@5 | MRR@5 | 平均耗时 |", "|---|---|---|---|"]
    names = {"bm25": "只用 BM25", "vector": "只用向量", "hybrid": "双路 + RRF（不重排）", "full": "双路 + RRF + 重排"}
    for m in MODES:
        lines.append(f"| {names[m]} | {pct(a[m]['section_hit@5'])} | {a[m]['mrr_section@5']:.3f} | {a[m]['latency_ms']} ms |")
    lines += ["", "## B. 多轮指代改写（多轮题，章节级命中）", "", "| 条件 | Hit Rate@5 | MRR@5 |", "|---|---|---|"]
    rn = {"raw": "不改写", "rewrite": "只用最近几轮改写", "summary+rewrite": "对话摘要 + 最近几轮改写"}
    for cond in ("raw", "rewrite", "summary+rewrite"):
        lines.append(f"| {rn[cond]} | {pct(b[cond]['section_hit@5'])} | {b[cond]['mrr_section@5']:.3f} |")
    lines += ["", "## C. 完整链路答案质量", "",
              f"- 答案准确率（裁判打分，满分 1 / 部分正确 0.5）：**{pct(s['accuracy'])}**，完全正确 {pct(s['fully_correct_rate'])}（{s['n']} 题，裁判调用失败 {s.get('n_judge_error', 0)} 题）",
              f"- 章节级 Hit Rate@5：{pct(s['section_hit@5'])}；MRR@5：{s.get('mrr@5', 0):.3f}；文档级 Hit Rate@5：{pct(s.get('doc_hit@5', 0))}",
              f"- 关键点覆盖率：{pct(s['keyword_coverage'])}；单题端到端耗时中位数：{s.get('latency_ms_median', 0)} ms"]
    if s.get("per_repo"):
        lines += ["", "### 分仓库表现", "", "| 仓库 | 题数 | 答案准确率 | 完全正确 | 章节 Hit@5 |", "|---|---|---|---|---|"]
        for repo, v in s["per_repo"].items():
            lines.append(f"| {repo} | {v['n']} | {pct(v['accuracy'])} | {pct(v['fully_correct'])} | {pct(v['hit@5'])} |")
    lines += ["", "## 逐题明细", "", "| 题号 | 仓库 | 裁判 | 命中 | 关键点 | 耗时 | 问题 |", "|---|---|---|---|---|---|---|"]
    for r_ in r["answers"]:
        lines.append(f"| {r_['id']} | {r_.get('repo', '')} | {r_['judge']['verdict']} | {'是' if r_['hit'] else '否'} "
                     f"| {r_['coverage']:.2f} | {r_.get('elapsed_ms', 0)} ms | {r_['question'][:40]} |")
    lines += ["", "## 多轮题改写后的查询", ""]
    for q in b["summary+rewrite"]["queries"]:
        lines.append(f"- {q['id']}：{q['query']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    asyncio.run(main())
