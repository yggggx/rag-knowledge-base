"""
FastAPI 服务：提供网页聊天界面和接口。

  GET  /                   网页
  GET  /api/stats          语料规模、缓存命中率、索引自动更新状态
  GET  /api/index/status   文档更新检查与自动重建的状态（需要密钥）
  POST /api/reindex        立即做一次增量重建（需要密钥）
  GET  /api/search         ?q=关键词&mode=bm25|vector|hybrid|full  只看检索结果（模式对比用，需要密钥，限流）
  GET  /api/eval           eval/results.json 里的评测结果
  POST /api/chat           问答，SSE 流式返回（需要密钥，限流）

鉴权：.env 里配置了 API_KEYS 之后，带 🔒 的接口必须带请求头 X-API-Key。
限流：问答和检索按调用方（密钥或来源 IP）每分钟计数，超限返回 429。
"""
import asyncio
import json

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import tracing, usage
from .auth import auth_enabled, require_api_key
from .config import PROJECT_DIR, STORE_HINT, settings
from .index import make_index
from .qa import QAService
from .ratelimit import rate_limit
from .watcher import IndexWatcher

index = make_index()
qa = QAService(index)
watcher = IndexWatcher(index)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # index / qa 是模块级对象（上面的 make_index() 按配置创建），这里只负责加载和检查
    if index.load():
        print(f"已加载索引（{type(index).__name__}）：{index.stats()}")
    else:
        print("还没有索引。请先运行：python ingest.py")
    # 语义缓存：启动时检查一次，连不上就直接报错退出，避免带着「以为有缓存其实没有」的状态运行
    if hasattr(qa.cache, "ping"):
        try:
            qa.cache.ping()
            print(f"语义缓存已连接 Redis（{qa.cache.server_search and '服务端向量检索' or '本地计算相似度'}）")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Redis 连接失败：{exc!r}。{STORE_HINT}") from exc
    print("接口鉴权：已启用" if auth_enabled() else "接口鉴权：未配置 API_KEYS，所有接口无需密钥即可调用（仅限本机开发）")
    task = None
    if settings.watch_enabled:
        task = asyncio.create_task(watcher.run())
        print(f"文档更新检查：每 {watcher.interval} 秒一次")
    try:
        yield
    finally:
        if task is not None:
            task.cancel()


async def sse(events, question: str = ""):
    """把事件字典编码成 SSE 文本帧。整次问答作为一条 Langfuse 追踪记录（没配置 Langfuse 时不产生任何影响）。"""
    answer = ""
    with tracing.observation("RAG 问答", "chain", {"question": question}) as obs:
        try:
            async for ev in events:
                if ev["type"] == "delta":
                    answer += ev["text"]
                elif ev["type"] == "done":
                    obs.finish(answer, metadata={"cached": ev["cached"], "first_token_ms": ev["first_token_ms"],
                                                 "sources": [s["title"] for s in ev["sources"]]})
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as exc:  # 兜底：不要让连接悄悄断掉
            yield f"data: {json.dumps({'type': 'error', 'message': f'服务器异常：{exc!r}'}, ensure_ascii=False)}\n\n"
    tracing.flush()


app = FastAPI(title="RAG 知识库", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []
    summary: str = ""   # 上一轮 done 事件里返回的对话摘要，前端原样带回


@app.post("/api/chat", dependencies=[Depends(rate_limit("chat", settings.rate_limit_chat_per_min))])
async def chat(req: ChatRequest):
    if not settings.has_key:
        raise HTTPException(400, "还没有配置 API key。把 .env 里的 SILICONFLOW_API_KEY 换成你自己的 key")
    if not req.question.strip():
        raise HTTPException(400, "问题不能为空")
    return StreamingResponse(sse(qa.run(req.question, req.history, req.summary), req.question), media_type="text/event-stream")


@app.get("/api/search", dependencies=[Depends(rate_limit("search", settings.rate_limit_search_per_min))])
async def search(q: str, mode: str = "full"):
    """mode: full / hybrid / bm25 / vector（评测消融用）"""
    if not settings.has_key:
        raise HTTPException(400, "还没有配置 API key")
    if not q.strip():
        raise HTTPException(400, "q 不能为空")
    hits, debug = await index.retrieve(q, mode=mode)
    return {"query": q, "hits": [{k: v for k, v in h.items() if k != "parent_text"} for h in hits], "debug": debug}


@app.get("/api/stats")
async def stats():
    return {"corpus": index.stats(), "cache": qa.cache.stats(), "models": {
        "chat": settings.chat_model, "embed": settings.embed_model, "rerank": settings.rerank_model},
        "usage": usage.session.by_stage(), "index_status": watcher.state, "auth_enabled": auth_enabled()}


@app.get("/api/index/status", dependencies=[Depends(require_api_key)])
async def index_status():
    return watcher.state


@app.post("/api/reindex", dependencies=[Depends(require_api_key)])
async def reindex():
    """手动触发一次增量重建。重建在后台进行，接口立刻返回；进度看 /api/index/status。"""
    if watcher.state["rebuilding"]:
        return {"ok": False, "note": "已有一次重建在进行中", "state": watcher.state}
    asyncio.create_task(watcher.rebuild("手动触发"))
    return {"ok": True, "note": "已开始增量重建", "state": watcher.state}


@app.get("/api/eval")
async def eval_results():
    """eval/eval_rag.py 的评测结果（results.json），网页「评测结果」标签用。没跑过评测就返回 ok=False。"""
    path = PROJECT_DIR / "eval" / "results.json"
    if not path.exists():
        return {"ok": False, "note": "还没有评测结果。在 rag-knowledge-base 目录运行 python eval/eval_rag.py"}
    r = json.loads(path.read_text("utf-8"))
    answers = [{k: a.get(k) for k in ("id", "type", "question", "query", "answer", "ref", "hit", "coverage", "judge", "top_titles", "gold_title")}
               for a in r.get("answers", [])]
    return {"ok": True, "model": r.get("model"), "corpus": r.get("corpus"), "ablation": r.get("ablation"),
            "rewrite": r.get("rewrite"), "summary": r.get("summary"), "answers": answers}


@app.get("/")
async def home():
    return FileResponse(PROJECT_DIR / "app" / "static" / "index.html")
