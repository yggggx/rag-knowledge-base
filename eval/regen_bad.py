"""
重出个别失效的题：文档内容变了，原来的参考答案和 gold 对不上，就在同一篇文档里换一个段落重新出题。

运行：python eval/regen_bad.py S08 M04 M06
"""
import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.index import make_index  # noqa: E402
from eval.gen_eval_set import gen, ok_multi, ok_single  # noqa: E402

HERE = Path(__file__).parent


async def main(ids: list[str]) -> None:
    if not settings.has_key:
        raise SystemExit("先在 .env 配置 API key")
    items = json.loads((HERE / "qa_set.json").read_text("utf-8"))
    by_id = {it["id"]: it for it in items}
    index = make_index()
    index.load()
    used = {it["gold"]["pid"] for it in items}
    rng = random.Random(11)

    for qid in ids:
        it = by_id[qid]
        doc_id = it["gold"]["doc_id"]
        cands = [
            p for p in index.parents.values()
            if p["doc_id"] == doc_id and 250 <= len(p["text"]) <= 1000 and p["pid"] not in used
        ]
        if not cands:
            # gold 里的 doc_id 可能是旧格式（少了 owner/repo 前缀），按路径后缀重新定位
            path = doc_id.split(":", 1)[-1]
            cands = [
                p for p in index.parents.values()
                if p["doc_id"].endswith(path) and 250 <= len(p["text"]) <= 1000 and p["pid"] not in used
            ]
        if not cands and doc_id.startswith("issue:"):
            # 原 issue 已不在当前抓取的 200 条里：换成同仓库的其它 issue 重新出题，保持「issue 类题目」的覆盖
            cands = [
                p for p in index.parents.values()
                if p["doc_id"].startswith("issue:") and 250 <= len(p["text"]) <= 1000 and p["pid"] not in used
            ]
        if not cands:
            print(f"  {qid}: {doc_id} 里没有可用段落，跳过")
            continue
        rng.shuffle(cands)
        got = None
        for p in cands[:3]:
            r = await gen_one(it["type"], p)
            if r:
                got = (p, r)
                break
        if not got:
            print(f"  {qid}: 出题失败，跳过")
            continue
        p, r = got
        if it["type"] == "single":
            it["question"] = r["question"].strip()
            it["history"] = []
        else:
            it["question"] = r["followup"].strip()
            it["history"] = [{"role": "user", "content": r["prev_question"].strip()},
                             {"role": "assistant", "content": r["prev_answer"].strip()}]
        it["answer"] = r.get("answer", "").strip()
        it["keywords"] = [k.strip() for k in r.get("keywords", []) if k]
        it["gold"] = {k: p[k] for k in ("pid", "title", "doc_id", "url")}
        used.add(p["pid"])
        print(f"  {qid} 重出：{it['question'][:50]}  （gold: {p['title'][:40]}）")

    (HERE / "qa_set.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")
    print("已写回 qa_set.json")


async def gen_one(kind: str, p: dict) -> dict | None:
    r = await gen(kind, p)
    if r and (ok_single(r) if kind == "single" else ok_multi(r)):
        return r
    return None


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a]
    if not args:
        raise SystemExit("用法：python eval/regen_bad.py S08 M04 M06")
    asyncio.run(main(args))
