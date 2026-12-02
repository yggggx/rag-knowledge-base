"""
生成 30 题评测集：22 道单轮题 + 8 道多轮指代题。运行：python eval/gen_eval_set.py

出题方式：从索引里挑父块，让「评测模型」（.env 里的 EVAL_MODEL，比被测系统更强）读父块出题，
给出参考答案与关键点；多轮题额外生成一轮"前置对话"，追问里用「它」指代前一轮提到的对象。
题目还要过一道规则过滤：必须自洽（不依赖"这个/那段代码"之类指代）、长度合理、追问必须含代词。

产物 eval/qa_set.json，每条：
  {"id", "type": "single"|"multi", "question", "history"(多轮题才有), "answer", "keywords", "gold": {pid, title, doc_id, url}}

注意：这是模型出的题，**必须人工过一遍**——题目是否自然、参考答案是否正确、gold 是否真的是答案所在的章节。
"""
import asyncio
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.index import KnowledgeIndex  # noqa: E402

OUT = Path(__file__).parent / "qa_set.json"
N_SINGLE, N_MULTI = 22, 8
BAD_WORDS = re.compile(r"片段|这段|这个代码|上面|如下|截图|示例代码")

SINGLE_PROMPT = (
    "下面是一篇技术文档的一个小节。请出一个 FastAPI 使用者真的会在群里问的问题，并给出参考答案。\n"
    "要求：\n"
    "1. 问题必须自洽：不看文档也能明白问的是什么，明确写出涉及的概念名（如 Header、Query、依赖项），不要用「这个」「它」指代；\n"
    "2. 口语化、自然，10～50 个字，不要照抄原文；\n"
    "3. 问题必须能仅凭这个小节回答；\n"
    "4. 参考答案简洁准确（1～3 句话）；keywords 给 3 个答案里必须出现的术语、数字或结论。\n"
    "只输出 JSON：{{\"question\": \"...\", \"answer\": \"...\", \"keywords\": [\"...\", \"...\", \"...\"]}}\n\n小节标题：{title}\n\n小节内容：\n{text}"
)
MULTI_PROMPT = (
    "下面是一篇技术文档的一个小节。请设计一段两轮对话，用来测试问答系统的「多轮指代改写」能力。\n"
    "要求：\n"
    "1. 第一轮：用户问一个与这个小节相关的问题（问题自洽，写出概念名），助手用 1～2 句回答，并在回答里**明确写出**某个具体对象 X 的名字；\n"
    "2. 第二轮：用户用「它」或「这个」指代 X 进行追问，追问里不能出现 X 的名字，但需要这个小节的信息才能回答；追问 10～40 个字；\n"
    "3. 给出追问的参考答案（1～3 句）和 3 个关键词。\n"
    "只输出 JSON：{{\"prev_question\": \"...\", \"prev_answer\": \"...\", \"followup\": \"...\", \"answer\": \"...\", \"keywords\": [\"...\", \"...\", \"...\"]}}\n\n小节标题：{title}\n\n小节内容：\n\n{text}"
)


def pick_parents(index: KnowledgeIndex) -> tuple[list[dict], list[dict]]:
    """按文档轮转挑选父块，保证题目覆盖尽量多的文档；issue 也出几道。"""
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for p in index.parents.values():
        if 250 <= len(p["text"]) <= 1000 and len(p.get("children", [])) >= 2:
            by_doc[p["doc_id"]].append(p)
    docs, issues = [], []
    for d, ps in sorted(by_doc.items()):
        (issues if d.startswith("issue:") else docs).append(d)
    rng = random.Random(42)
    rng.shuffle(docs)
    rng.shuffle(issues)

    def take(buckets, n_docs, exclude=()):
        out = []
        for d in buckets:
            if len(out) >= n_docs:
                break
            if d in exclude:
                continue
            out.append(rng.choice(by_doc[d]))
        return out

    single = take(docs, 19) + take(issues, 6)  # 多备几道，过滤掉的题用备选补上
    used = {p["doc_id"] for p in single}
    multi = take(docs, N_MULTI, exclude=used) + take(issues, N_MULTI, exclude=used)
    return single, multi[:N_MULTI]


def ok_single(r: dict) -> bool:
    q = (r.get("question") or "").strip()
    return bool(q) and 8 <= len(q) <= 60 and not BAD_WORDS.search(q) and not re.search(r"(?<![A-Za-z])它|这个", q)


def ok_multi(r: dict) -> bool:
    f = (r.get("followup") or "").strip()
    return bool(f) and 6 <= len(f) <= 60 and re.search(r"它|这个", f) and bool(r.get("prev_answer"))


async def gen(kind: str, p: dict) -> dict | None:
    prompt = (SINGLE_PROMPT if kind == "single" else MULTI_PROMPT).format(text=p["text"][:1500], title=p["title"])
    for _ in range(2):
        try:
            r = await llm.chat_json([{"role": "user", "content": prompt}], temperature=0.8, model=settings.eval_model)
        except llm.LLMError as exc:
            print(f"  跳过（{str(exc)[:60]}）")
            return None
        if (ok_single if kind == "single" else ok_multi)(r):
            return r
    return None


async def main():
    if not settings.has_key:
        raise SystemExit("先在 .env 配置 API key")
    index = KnowledgeIndex()
    if not index.load():
        raise SystemExit("还没有索引，先运行 python ingest.py")
    print(f"出题模型：{settings.eval_model}")
    singles, multis = pick_parents(index)
    items = []

    def gold(p):
        return {k: p[k] for k in ("pid", "title", "doc_id", "url")}

    i = 0
    for p in singles:
        if len(items) >= N_SINGLE:
            break
        r = await gen("single", p)
        if r:
            i += 1
            items.append({"id": f"S{i:02d}", "type": "single", "question": r["question"].strip(), "history": [],
                          "answer": r.get("answer", "").strip(), "keywords": [k.strip() for k in r.get("keywords", []) if k],
                          "gold": gold(p)})
            print(f"  [{items[-1]['id']}] {items[-1]['question'][:50]}")
        else:
            print(f"  跳过不合格题：{p['title'][:40]}")
    i = 0
    for p in multis:
        if len(items) >= N_SINGLE + N_MULTI:
            break
        r = await gen("multi", p)
        if r:
            i += 1
            items.append({"id": f"M{i:02d}", "type": "multi", "question": r["followup"].strip(),
                          "history": [{"role": "user", "content": r["prev_question"].strip()},
                                      {"role": "assistant", "content": r["prev_answer"].strip()}],
                          "answer": r.get("answer", "").strip(), "keywords": [k.strip() for k in r.get("keywords", []) if k],
                          "gold": gold(p)})
            print(f"  [{items[-1]['id']}] {items[-1]['question'][:40]}   （前置：{r['prev_question'].strip()[:28]}）")
    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n共 {len(items)} 题（单轮 {sum(1 for x in items if x['type']=='single')}，多轮 {sum(1 for x in items if x['type']=='multi')}），已写入 {OUT}。")


if __name__ == "__main__":
    asyncio.run(main())
