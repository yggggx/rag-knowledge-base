"""
问答服务：把「检索」和「生成」串起来，一次问答走完下面 5 步，每一步都产出一个事件（event）推给前端：

  1. 查询改写   —— 用「对话摘要 + 最近几轮」把「它的保修期」改写成「XX 产品保修期」，解决检索漂移
  2. 语义缓存   —— 改写后的向量和历史问题足够像，直接复用答案（省 token；存在 Redis 里，见 cache.py）
  3. 双路召回   —— BM25 + 向量各取 20 条，RRF 融合
  4. 精排       —— bge-reranker 对 20 个候选打分取前 5
  5. 流式生成   —— 父块作为上下文交给模型，答案按句带 [n] 引用
  6. 更新摘要   —— 回答完更新对话摘要，随 done 事件返回给前端，下一轮改写时带回
"""
import re
import time
from typing import AsyncIterator

import numpy as np

from . import llm
from .cache import make_cache
from .config import settings
from .index import KnowledgeIndex

PRONOUN_RE = re.compile(r"(?<![A-Za-z])它|这个|那个|这些|那些")
CLARIFY_TEXT = (
    "你的问题里有「它」或「这个」，但这是对话的第一句，我还不知道它指的是什么。\n"
    "能补充一下具体是哪个功能或参数吗？例如先问「FastAPI 怎么声明一个请求头参数？」，"
    "再追问「它和普通参数有什么区别？」"
)

REWRITE_SYSTEM = (
    "你是检索查询改写器。根据对话摘要和最近几轮对话，把用户的最新问题改写成一个不依赖上下文、可以单独理解的搜索查询。\n"
    "要求：保留专有名词、英文术语和数字；把代词（它/这个/那个）替换成摘要或历史里提到的具体对象；"
    "如果问题本身已经完整，就原样输出。只输出 JSON：{\"query\": \"改写后的查询\"}"
)

SUMMARY_SYSTEM = (
    "你是对话摘要器。用不超过 2 句话概括到目前为止用户想了解什么、已经得到了哪些结论，"
    "保留专有名词和英文术语原文（它们下一轮可能被「它」指代）。只输出摘要正文，不要加标题。"
)

ANSWER_SYSTEM = (
    "你是技术文档助手。只能根据下面给出的「参考资料」回答问题。\n"
    "规则：\n"
    "1. 每句话后面用 [n] 标注它来自第几条参考资料，例如：FastAPI 基于 Starlette 构建 [1]。\n"
    "2. 资料里没有的内容不要编造；资料不足以回答时直接说「根据现有资料无法回答」。\n"
    "3. 用中文回答，代码、命令、英文术语保留原文。\n"
    "4. 回答简洁，先给结论，必要时给代码示例。\n"
    "5. 如果用户问题里有「它 / 这个 / 那个」这类代词，而参考资料和补充说明都无法确定它指的是什么，"
    "不要猜，直接反问用户具体指的是哪个功能或参数。"
)


def build_answer_messages(question: str, query: str, context: str) -> list[dict]:
    """回答模型拿到的是：参考资料 + 用户原话 +（如果有改写）改写后的独立查询。
    把改写结果也给回答模型，它才知道「它」指的是什么。"""
    hint = f"\n（结合对话历史，这个问题实际在问：{query}）" if query and query != question else ""
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"参考资料：\n{context or '（没有检索到相关资料）'}\n\n问题：{question}{hint}"},
    ]


class QAService:
    def __init__(self, index: KnowledgeIndex):
        self.index = index
        # 语义缓存：Redis 或进程内存，由 .env 的 CACHE_BACKEND 决定（实现见 cache.py）
        self.cache = make_cache()

    async def rewrite_query(self, question: str, history: list[dict], summary: str = "", use_summary: bool = True) -> str:
        """把最新问题改写成独立查询。summary 是前几轮累积的对话摘要（可为空）。"""
        if not history:
            return question
        recent = history[-6:]
        lines = "\n".join(f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:300]}" for m in recent)
        summary_block = f"对话摘要：{summary}\n\n" if (summary and use_summary) else ""
        try:
            result = await llm.chat_json(
                [
                    {"role": "system", "content": REWRITE_SYSTEM},
                    {"role": "user", "content": f"{summary_block}对话历史：\n{lines}\n\n最新问题：{question}\n\n改写后的独立查询："},
                ],
                stage="rewrite",
            )
            return (result.get("query") or "").strip() or question
        except llm.LLMError:
            return question  # 改写失败就退回原问题，不影响主流程

    def _build_context(self, hits: list[dict]) -> tuple[str, list[dict]]:
        parts, sources = [], []
        for i, h in enumerate(hits, 1):
            parts.append(f"[{i}] 来源：{h['title']}\n{h['parent_text'][:1500]}")
            sources.append({"n": i, "title": h["title"], "url": h["url"], "score": h["score"], "child_text": h["child_text"]})
        return "\n\n".join(parts), sources

    async def run(self, question: str, history: list[dict], summary: str = "") -> AsyncIterator[dict]:
        """一次完整问答。产出的事件见文件头部说明。summary 由前端在上一轮 done 事件里拿到并回传。"""
        t0 = time.perf_counter()
        try:
            # 0. 兜底规则：对话刚开始、问题里却有「它 / 这个」——没人知道指什么。
            #    小模型不一定肯主动反问，所以这里不检索、不调模型，直接请用户补充，省一次调用。
            if not history and not summary and PRONOUN_RE.search(question):
                yield {"type": "query", "query": question, "rewritten": False, "note": "问题里有代词但没有上下文"}
                for chunk in _chunks(CLARIFY_TEXT, 6):
                    yield {"type": "delta", "text": chunk}
                yield {"type": "done", "cached": False, "sources": [], "debug": {}, "usage": {}, "summary": "",
                       "rewrite_ms": 0, "retrieve_ms": 0, "first_token_ms": int((time.perf_counter() - t0) * 1000),
                       "total_ms": int((time.perf_counter() - t0) * 1000)}
                return

            # 1. 查询改写（对话摘要 + 最近几轮）
            query = await self.rewrite_query(question, history, summary)
            yield {"type": "query", "query": query, "rewritten": query != question}

            # 2. 语义缓存
            qvec = await self.index._query_vector(query)
            t_rewrite = time.perf_counter()
            cached = self.cache.lookup(qvec)
            if cached is not None:
                for chunk in _chunks(cached["answer"], 12):
                    yield {"type": "delta", "text": chunk}
                yield {
                    "type": "done", "cached": True, "cache_score": cached["score"],
                    "sources": cached["sources"], "debug": {}, "usage": {}, "summary": summary,
                    "rewrite_ms": int((t_rewrite - t0) * 1000), "retrieve_ms": 0, "first_token_ms": 0,
                    "total_ms": int((time.perf_counter() - t0) * 1000),
                }
                return

            # 3+4. 双路召回 -> RRF 融合 -> 精排（复用上面算好的问题向量，不再调一次 embedding 接口）
            hits, debug = await self.index.retrieve(query, q_vec=qvec)
            t_retrieve = time.perf_counter()
            context, sources = self._build_context(hits)
            yield {"type": "sources", "items": sources, "debug": debug}

            # 5. 流式生成
            messages = build_answer_messages(question, query, context)
            meta: dict = {}
            answer, first_token_ms = "", None
            async for piece in llm.chat_stream(messages, meta=meta, stage="answer"):
                if first_token_ms is None:
                    first_token_ms = int((time.perf_counter() - t0) * 1000)
                answer += piece
                yield {"type": "delta", "text": piece}

            self.cache.add(qvec, query, answer, sources)
            # 6. 更新对话摘要，下一轮改写时用（不阻塞首字，在答案流完之后做）
            new_summary = await self._make_summary(history, question, answer, summary)
            yield {
                "type": "done", "cached": False, "sources": sources, "debug": debug, "usage": meta.get("usage", {}),
                "summary": new_summary,
                "rewrite_ms": int((t_rewrite - t0) * 1000),
                "retrieve_ms": int((t_retrieve - t_rewrite) * 1000),
                "first_token_ms": first_token_ms or 0,
                "total_ms": int((time.perf_counter() - t0) * 1000),
            }
        except llm.LLMError as exc:
            yield {"type": "error", "message": str(exc)}

    async def _make_summary(self, history: list[dict], question: str, answer: str, previous: str) -> str:
        """旧摘要 + 本轮问答 -> 新摘要。失败就沿用旧摘要，不影响主流程。"""
        turn = f"用户：{question}\n助手：{answer[:600]}"
        try:
            text = await llm.chat_text(
                [{"role": "system", "content": SUMMARY_SYSTEM},
                 {"role": "user", "content": f"之前的摘要：{previous or '（无）'}\n本轮对话：\n{turn}\n\n更新后的摘要："}],
                stage="summary",
            )
            return text.strip() or previous
        except llm.LLMError:
            return previous


def _chunks(text: str, n: int) -> list[str]:
    """把一段完整文本切成 n 份，用来模拟流式输出（缓存命中时没有真正的流）。"""
    size = max(1, len(text) // n)
    return [text[i : i + size] for i in range(0, len(text), size)]
