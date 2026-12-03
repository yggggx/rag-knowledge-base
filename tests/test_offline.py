"""
离线测试：不需要网络、不需要 API Key、不需要数据库。运行：python tests/test_offline.py
GitHub Actions 的 CI 跑的就是这个文件。
"""
import asyncio
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from app import cost, ratelimit, sources, usage  # noqa: E402
from app.cache import MemorySemanticCache  # noqa: E402
from app.chunker import chunk_document  # noqa: E402
from app.config import settings  # noqa: E402
from app.sources import _parse_repo_spec, _rst_to_markdown, local_fingerprint  # noqa: E402

PASSED = []


def check(name, cond):
    PASSED.append((name, bool(cond)))
    print(("✓" if cond else "✗"), name)


# ---------- 切分 ----------
doc = {"id": "doc:a", "title": "测试文档", "url": "https://example.com/a", "kind": "doc", "sha": "",
       "text": "# 第一节\n\n" + ("这是一段用来测试切分的中文正文。" * 40) + "\n\n## 小节\n\n" + ("Second paragraph for testing. " * 60)}
parents = chunk_document(doc)
children = [c for p in parents for c in p["children"]]
check("父子块切分：父块不超过 parent_chars", all(len(p["text"]) <= settings.parent_chars + 5 for p in parents))
check("父子块切分：子块不超过 child_chars（加上标题前缀）", all(len(c["text"]) <= settings.child_chars + 60 for c in children))
check("父子块切分：每个子块都挂在某个父块下面", all(any(c in p["children"] for p in parents) for c in children))
check("父子块切分：子块 hash 等于内容 hash（增量复用的依据）", all(c["hash"] == c["cid"] for c in children))

# ---------- 语义缓存（内存实现） ----------
cache = MemorySemanticCache(threshold=0.95)
v1 = np.zeros(8, dtype=np.float32); v1[0] = 1
v2 = np.zeros(8, dtype=np.float32); v2[0], v2[1] = 0.99, 0.14
v3 = np.zeros(8, dtype=np.float32); v3[1] = 1
cache.add(v1, "q1", "答案", [])
check("语义缓存：完全相同的问题命中", cache.lookup(v1) is not None)
check("语义缓存：高度相似的问题命中", cache.lookup(v2 / np.linalg.norm(v2)) is not None)
check("语义缓存：无关问题不命中", cache.lookup(v3) is None)
check("语义缓存：命中/未命中计数", cache.stats()["hits"] == 2 and cache.stats()["misses"] == 1)

# ---------- token 用量与成本折算 ----------
with usage.record() as rec:
    rec.calls.clear()
    usage.log("answer", "chat", "THUDM/GLM-4-9B-0414", {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}, 0)
    usage.log("answer", "chat", "deepseek-ai/DeepSeek-V4-Flash", {"prompt_tokens": 1000000, "completion_tokens": 1000000, "total_tokens": 2000000}, 0)
check("用量记录：按阶段汇总 token", rec.tokens("answer")["total_tokens"] == 2000140)
check("成本折算：按单价表计算（1M 输入 + 1M 输出 = 3 + 9 元）", abs(rec.cost_yuan()["yuan"] - 12.0) < 1e-6)
check("成本折算：没有单价的模型返回未知而不是 0", cost.cost_yuan("unknown/model", 10, 10) is None)

# ---------- 鉴权 ----------
import app.auth as auth  # noqa: E402
from starlette.requests import Request  # noqa: E402


class _Conn:
    host = "1.2.3.4"


def _request(headers=None):
    scope = {"type": "http", "method": "GET", "path": "/", "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
             "query_string": b"", "client": ("1.2.3.4", 1)}
    return Request(scope)


async def _auth():
    saved = settings.api_keys
    try:
        settings.api_keys = ""
        ok_off = await auth.require_api_key(_request(), None)
        settings.api_keys = "k1, k2"
        try:
            await auth.require_api_key(_request(), None); no_key = False
        except Exception as ok:  # noqa: BLE001
            no_key = getattr(ok, "status_code", None) == 401
        good = await auth.require_api_key(_request(), "k2")
        try:
            await auth.require_api_key(_request(), "bad"); bad_key = False
        except Exception as e2:  # noqa: BLE001
            bad_key = getattr(e2, "status_code", None) == 401
        return ok_off, no_key, good == "k2", bad_key
    finally:
        settings.api_keys = saved


ok_off, no_key, good, bad_key = asyncio.run(_auth())
check("鉴权：未配置密钥时放行", ok_off == "anonymous")
check("鉴权：配置后不带密钥返回 401", no_key)
check("鉴权：正确的密钥通过", good)
check("鉴权：错误的密钥返回 401", bad_key)

# ---------- 限流（内存计数） ----------
lim = ratelimit.RateLimiter.__new__(ratelimit.RateLimiter)
lim.client = None
lim._memory = {}
status = []
for i in range(4):
    try:
        lim.check("t", "caller", _request(), 3)
        status.append(200)
    except Exception as exc:  # noqa: BLE001
        status.append(getattr(exc, "status_code", None))
check("限流：限额 3 次，第 4 次返回 429", status == [200, 200, 200, 429])
check("限流：不同调用方分别计数", (lim._memory.clear() or lim.check("t", "other", _request(), 1)) is None)

# ---------- 语料来源 ----------
check("仓库配置解析", _parse_repo_spec("owner/repo@main:docs/en, docs/zh") == ("owner/repo", "main", ["docs/en", "docs/zh"]))
check("rst 标题转换", "# 标题" in _rst_to_markdown("标题\n=====\n\n正文"))
with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "a.md").write_text("hello", "utf-8")
    f1 = local_fingerprint(tmp)
    Path(tmp, "b.md").write_text("world", "utf-8")
    f2 = local_fingerprint(tmp)
check("本地文档指纹：目录内容变化后指纹改变", f1 != f2)
check("本地文档指纹：目录不存在时返回空串而不是报错", local_fingerprint(tmp + "_missing") == "")

# ---------- 追加语料目录（EXTRA_DOCS_DIR）：mcp-doc-extract 抽出来的表格 Markdown 并进语料 ----------
async def _extra_docs(tmp):
    saved_local, saved_extra = settings.local_docs_dir, settings.extra_docs_dir
    saved_github = (settings.github_doc_repos, settings.github_repo, settings.github_issue_repos, settings.github_issue_limit)
    try:
        settings.local_docs_dir = ""
        settings.github_doc_repos, settings.github_repo, settings.github_issue_repos, settings.github_issue_limit = "", "", "", 0
        settings.extra_docs_dir = tmp
        return await sources.load_corpus_async(log=lambda _: None)
    finally:
        settings.local_docs_dir, settings.extra_docs_dir = saved_local, saved_extra
        settings.github_doc_repos, settings.github_repo, settings.github_issue_repos, settings.github_issue_limit = saved_github


with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "scanned.md").write_text("# scanned\n\n| 订单号 |\n|---|\n| A1 |", "utf-8")
    docs = asyncio.run(_extra_docs(tmp))
check("追加语料目录：目录里的 Markdown 被并进语料", len(docs) == 1 and docs[0]["id"] == "local:scanned.md" and "A1" in docs[0]["text"])
check("追加语料目录：目录不存在时语料为空而不报错", asyncio.run(_extra_docs(tmp + "_missing")) == [])

# ---------- 用量记录嵌套：里层的调用同时记进外层 ----------
async def _nested():
    with usage.record() as outer:
        usage.log("a", "chat", "m", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, 0.0)
        with usage.record() as inner:
            usage.log("b", "chat", "m", {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}, 0.0)
    return outer.tokens()["total_tokens"], inner.tokens()["total_tokens"]
outer_total, inner_total = asyncio.run(_nested())
check("用量记录：嵌套时外层收到全部 2 次调用、内层只收到自己的 1 次", (outer_total, inner_total) == (9, 7))

failed = [n for n, ok_ in PASSED if not ok_]
print(f"\n{len(PASSED) - len(failed)}/{len(PASSED)} 项通过" + (f"，未通过：{failed}" if failed else ""))
sys.exit(1 if failed else 0)
