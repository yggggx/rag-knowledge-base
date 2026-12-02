"""
把评测集扩充到 120 题：在原有 30 题（FastAPI 语料）之后，从新语料的各个仓库里再出 90 题。
运行：python eval/gen_eval_more.py      （需要 .env 里的 EVAL_MODEL）

出题方式与 gen_eval_set.py 相同：让评测模型读一个父块出题，给出参考答案和关键点；多轮题额外生成一轮用「它」指代的前置对话。
不同之处是按仓库轮流挑段落，保证题目覆盖到每个仓库，而不是集中在某一个文档特别多的仓库。

产物：追加到 eval/qa_set.json（原有题目的编号和内容不变；新题编号接着原来的往后排）。
注意：这是模型出的题，**必须人工过一遍**——题目是否自然、参考答案是否正确、gold 是否真的是答案所在的章节。
"""
import asyncio
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.index import make_index  # noqa: E402
from eval.gen_eval_set import BAD_WORDS, gen, ok_multi, ok_single  # noqa: E402

OUT = Path(__file__).parent / "qa_set.json"
TARGET_SINGLE, TARGET_MULTI = 88, 32     # 最终单轮 / 多轮的题数，共 120 题（多备几道，过滤掉的题用备选补上）
SINGLE_PROMPT = (
    "下面是一篇技术文档的一个小节。请出一个使用这项技术的开发者真的会在群里问的问题，并给出参考答案。\n"
    "要求：\n"
    "1. 问题必须自洽：不看文档也能明白问的是什么，明确写出涉及的产品名或概念名，不要用「这个」「它」指代；\n"
    "2. 口语化、自然，10～50 个字，用中文提问，产品名和专有名词保留英文原文，不要照抄原文；\n"
    "3. 问题必须能仅凭这个小节回答；\n"
    "4. 参考答案简洁准确（1～3 句话）；keywords 给 3 个答案里必须出现的术语、数字或结论。\n"
    "只输出 JSON：{{\"question\": \"...\", \"answer\": \"...\", \"keywords\": [\"...\", \"...\", \"...\"]}}\n\n小节标题：{title}\n\n小节内容：{text}"
)


def repo_of(p: dict) -> str:
    """doc_id 形如 "doc:owner/repo/path/to/file.md" -> "owner/repo"；issue 记为 "issues"。"""
    return "/".join(p["doc_id"].split(":")[1].split("/")[:2]) if p["doc_id"].startswith("doc:") else "issues"


def pick_parents(index) -> tuple[list[dict], list[dict]]:
    """按仓库分组后轮流挑父块：每一轮从每个仓库各取一个，直到数量够。"""
    n_children: dict[str, int] = defaultdict(int)
    for c in index.children.values():          # 从数据库加载的父块不带 children 列表，这里按子块统计
        n_children[c["pid"]] += 1
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for p in index.parents.values():
        if 250 <= len(p["text"]) <= 1000 and n_children.get(p["pid"], 0) >= 2:
            by_repo[repo_of(p)].append(p)
    rng = random.Random(7)
    for ps in by_repo.values():
        rng.shuffle(ps)
    order = []
    i = 0
    while len(order) < (TARGET_SINGLE + TARGET_MULTI) * 2:
        took = False
        for repo in sorted(by_repo):
            if i < len(by_repo[repo]):
                order.append(by_repo[repo][i])
                took = True
        if not took:
            break
        i += 1
    return order[: TARGET_SINGLE * 2], order[TARGET_SINGLE * 2:]


async def gen_one(kind: str, p: dict) -> dict | None:
    prompt = SINGLE_PROMPT.format(text=p["text"][:1500], title=p["title"])
    if kind == "single":
        for _ in range(2):
            try:
                r = await llm.chat_json([{"role": "user", "content": prompt}], temperature=0.8, model=settings.eval_model)
            except llm.LLMError as exc:
                print(f"  跳过（{str(exc)[:60]}）")
                return None
            if ok_single(r):
                return r
        return None
    return await gen("multi", p)


async def main():
    if not settings.has_key:
        raise SystemExit("先在 .env 配置 API key")
    items = json.loads(OUT.read_text("utf-8")) if OUT.exists() else []
    n_single = sum(1 for x in items if x["type"] == "single")
    n_multi = sum(1 for x in items if x["type"] == "multi")
    need_single, need_multi = max(0, TARGET_SINGLE - n_single), max(0, TARGET_MULTI - n_multi)
    print(f"已有 {len(items)} 题（单轮 {n_single}，多轮 {n_multi}）；还需要单轮 {need_single}、多轮 {need_multi}。出题模型：{settings.eval_model}")
    if not (need_single or need_multi):
        return
    index = make_index()
    if not index.load():
        raise SystemExit("还没有索引，先运行 python ingest.py")
    singles, multis = pick_parents(index)

    def gold(p):
        return {k: p[k] for k in ("pid", "title", "doc_id", "url")}

    used = {x["gold"]["pid"] for x in items}   # 已经出过题的段落不再重复出题
    for p in singles:
        if need_single <= 0:
            break
        if p["pid"] in used:
            continue
        r = await gen_one("single", p)
        if r:
            used.add(p["pid"])
        if r:
            n_single += 1
            need_single -= 1
            items.append({"id": f"S{n_single:02d}", "type": "single", "question": r["question"].strip(), "history": [],
                          "answer": r.get("answer", "").strip(), "keywords": [k.strip() for k in r.get("keywords", []) if k],
                          "gold": gold(p), "repo": repo_of(p)})
            print(f"  [{items[-1]['id']}] ({repo_of(p).split('/')[-1]}) {items[-1]['question'][:48]}")
    for p in multis:
        if need_multi <= 0:
            break
        if p["pid"] in used:
            continue
        r = await gen_one("multi", p)
        if r:
            used.add(p["pid"])
        if r:
            n_multi += 1
            need_multi -= 1
            items.append({"id": f"M{n_multi:02d}", "type": "multi", "question": r["followup"].strip(),
                          "history": [{"role": "user", "content": r["prev_question"].strip()},
                                      {"role": "assistant", "content": r["prev_answer"].strip()}],
                          "answer": r.get("answer", "").strip(), "keywords": [k.strip() for k in r.get("keywords", []) if k],
                          "gold": gold(p), "repo": repo_of(p)})
            print(f"  [{items[-1]['id']}] ({repo_of(p).split('/')[-1]}) {items[-1]['question'][:40]}")
    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n共 {len(items)} 题（单轮 {n_single}，多轮 {n_multi}），已写入 {OUT}。")
    from collections import Counter
    print("按仓库：", dict(Counter(x.get("repo", "fastapi/fastapi") for x in items).most_common()))


if __name__ == "__main__":
    asyncio.run(main())
