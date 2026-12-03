"""
与大模型平台通信的唯一出口。三类调用：
  chat_stream  —— 流式对话（SSE 逐字返回）
  embed        —— 把文本变成向量
  rerank       —— 对候选片段精排

所有请求都带「超时 + 重试 + 指数退避」：遇到限流(429)或服务端错误(5xx)就等 1s、2s、4s... 再试。
"""
import asyncio
import json
import time
from typing import AsyncIterator

import httpx

from . import tracing, usage
from .config import settings


class LLMError(Exception):
    """模型调用失败。message 会写成给零基础同学看得的提示。"""


def _friendly(status: int, body: str) -> str:
    hint = {
        401: "API key 不对或没填。打开仓库根目录的 .env 检查 SILICONFLOW_API_KEY",
        403: "没有权限。硅基流动的免费模型需要先在官网做实名认证",
        404: "模型名不存在。去官网「模型广场」复制完整的模型 ID 填到 .env",
        429: "请求太频繁（限流）。稍等几秒再试，或换付费版模型",
        400: "请求格式不对（多半是模型不支持这种输入，比如视觉模型名填错）",
    }.get(status, "模型服务返回错误")
    return f"[HTTP {status}] {hint}\n原始返回：{body[:300]}"


async def _post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    payload: dict,
    *,
    stream: bool = False,
    max_retries: int = 4,
):
    headers = {"Authorization": f"Bearer {settings.api_key}"}
    delay = 1.0
    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            if stream:
                request = client.build_request("POST", url, json=payload, headers=headers)
                response = await client.send(request, stream=True)
            else:
                response = await client.post(url, json=payload, headers=headers)
            if response.status_code == 200:
                return response
            body = response.text
            # 这类错误重试也没用，直接抛出
            if response.status_code in (401, 403, 404):
                raise LLMError(_friendly(response.status_code, body))
            if response.status_code == 400:
                # 硅基流动偶发把正常请求判成「参数不合法」（code 20015），同一条请求重发就好；
                # 模型名填错这类真错误重试两次后照样抛出来
                if attempt >= 2:
                    raise LLMError(_friendly(response.status_code, body))
                last_error = _friendly(response.status_code, body)
                await response.aclose()
                await asyncio.sleep(1.0)
                continue
            last_error = _friendly(response.status_code, body)
            await response.aclose()
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = f"网络问题：{exc!r}"
        if attempt < max_retries:
            await asyncio.sleep(delay)
            delay *= 2
    raise LLMError(f"重试 {max_retries} 次后仍失败：{last_error}")


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=120, write=30, pool=10))


async def chat_stream(messages: list[dict], temperature: float = 0.3, meta: dict | None = None,
                      stage: str = "chat") -> AsyncIterator[str]:
    """逐段产出助手回复的文本增量。token 用量会写进 meta['usage']（如果传了 meta）。
    stage 用来说明这次调用属于哪个阶段（answer / rewrite / summary ...），用量记录按阶段汇总。"""
    payload = {
        "model": settings.chat_model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    used = {}
    pieces: list[str] = []
    t0 = time.perf_counter()
    with tracing.observation(stage, "generation", messages, settings.chat_model) as gen:
        async with _client() as client:
            response = await _post_with_retry(
                client, f"{settings.base_url}/chat/completions", payload, stream=True
            )
            try:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("usage"):
                        used = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            pieces.append(delta["content"])
                            yield delta["content"]
            finally:
                await response.aclose()
    usage.log(stage, "chat", settings.chat_model, used, t0, stream=True)
    gen.finish("".join(pieces), used)
    if meta is not None:
        meta["usage"] = used


async def chat_text(messages: list[dict], temperature: float = 0.0, model: str | None = None,
                    stage: str = "chat") -> str:
    """非流式对话，直接返回完整文本（摘要、评审这类不需要打字机效果的场合用）。model 可临时指定别的模型。"""
    payload = {"model": model or settings.chat_model, "messages": messages, "temperature": temperature, "stream": False}
    t0 = time.perf_counter()
    with tracing.observation(stage, "generation", messages, payload["model"]) as gen:
        async with _client() as client:
            response = await _post_with_retry(client, f"{settings.base_url}/chat/completions", payload)
        data = response.json()
        text = data["choices"][0]["message"]["content"]
        usage.log(stage, "chat", payload["model"], data.get("usage"), t0)
        gen.finish(text, data.get("usage"))
    return text


async def chat_json(messages: list[dict], temperature: float = 0.0, model: str | None = None,
                    stage: str = "chat") -> dict:
    """要求模型输出 JSON，并做容错解析。解析失败抛 LLMError（调用方决定是重试还是跳过）。"""
    payload = {
        "model": model or settings.chat_model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    t0 = time.perf_counter()
    with tracing.observation(stage, "generation", messages, payload["model"]) as gen:
        async with _client() as client:
            response = await _post_with_retry(client, f"{settings.base_url}/chat/completions", payload)
        data = response.json()
        usage.log(stage, "chat", payload["model"], data.get("usage"), t0)
        text = data["choices"][0]["message"]["content"].strip()
        gen.finish(text, data.get("usage"))
    try:
        return parse_json_loose(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"模型输出的 JSON 不合法：{exc.msg}；开头：{text[:80]}") from exc


def parse_json_loose(text: str) -> dict:
    """模型有时会用 ```json 包起来，或前后带废话，这里尽量把 JSON 抠出来。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise LLMError(f"模型没有返回 JSON：{text[:200]}")
    return json.loads(text[start : end + 1])


async def embed(texts: list[str], batch_size: int = 32, stage: str = "embed") -> list[list[float]]:
    """批量向量化。bge-m3 单次最多 32 条输入左右，分批处理。"""
    vectors: list[list[float]] = []
    async with _client() as client:
        for i in range(0, len(texts), batch_size):
            batch = [t if t.strip() else " " for t in texts[i : i + batch_size]]
            payload = {"model": settings.embed_model, "input": batch}
            t0 = time.perf_counter()
            with tracing.observation(stage, "embedding", batch, settings.embed_model) as gen:
                response = await _post_with_retry(client, f"{settings.base_url}/embeddings", payload)
                data = response.json()
                usage.log(stage, "embed", settings.embed_model, data.get("usage"), t0, items=len(batch))
                gen.finish({"items": len(batch)}, data.get("usage"))
            data = sorted(data["data"], key=lambda d: d["index"])
            vectors.extend(item["embedding"] for item in data)
    return vectors


async def rerank(query: str, documents: list[str], top_n: int, stage: str = "rerank") -> list[dict]:
    """返回 [{'index': 原列表下标, 'score': 相关度}, ...] 按分数从高到低。
    这个接口不返回 token 用量，用量记录里 token 记为 None（bge-reranker 目前免费，不影响金额）。"""
    if not documents:
        return []
    payload = {
        "model": settings.rerank_model,
        "query": query,
        "documents": documents,
        "top_n": min(top_n, len(documents)),
        "return_documents": False,
    }
    t0 = time.perf_counter()
    with tracing.observation(stage, "retriever", {"query": query, "documents": len(documents)}, settings.rerank_model) as obs:
        async with _client() as client:
            response = await _post_with_retry(client, f"{settings.base_url}/rerank", payload)
        usage.log(stage, "rerank", settings.rerank_model, None, t0, documents=len(documents))
        results = response.json()["results"]
        obs.finish({"top": [{"index": r["index"], "score": float(r["relevance_score"])} for r in results]})
    return sorted(
        ({"index": r["index"], "score": float(r["relevance_score"])} for r in results),
        key=lambda r: r["score"],
        reverse=True,
    )


async def vision_json(image_base64: str, prompt: str, stage: str = "vision") -> dict:
    """给视觉模型一张图（base64 PNG），要求返回 JSON。"""
    payload = {
        "model": settings.vl_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    t0 = time.perf_counter()
    with tracing.observation(stage, "generation", [{"prompt": prompt}], settings.vl_model) as gen:
        async with _client() as client:
            response = await _post_with_retry(client, f"{settings.base_url}/chat/completions", payload)
        data = response.json()
        usage.log(stage, "chat", settings.vl_model, data.get("usage"), t0, vision=True)
        text = data["choices"][0]["message"]["content"].strip()
        gen.finish(text, data.get("usage"))
    try:
        return parse_json_loose(text)
    except (LLMError, json.JSONDecodeError):
        # OCR 类模型可能直接吐文字而不是 JSON：当作纯文本值。
        # 模型没有自报置信度，这里给一个固定的中高值（想拿到真实的逐格置信分，换会输出 JSON 的 VL 模型）
        return {"value": text, "confidence": 0.7}


async def vision_json_list(image_base64: str, prompt: str, stage: str = "vision") -> list:
    """给视觉模型一张图（base64 PNG），要求返回 JSON 数组（按行批量读值用）。数组解析失败抛 LLMError，不猜。"""
    payload = {
        "model": settings.vl_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
    }
    t0 = time.perf_counter()
    with tracing.observation(stage, "generation", [{"prompt": prompt}], settings.vl_model) as gen:
        async with _client() as client:
            response = await _post_with_retry(client, f"{settings.base_url}/chat/completions", payload)
        data = response.json()
        usage.log(stage, "chat", settings.vl_model, data.get("usage"), t0, vision=True)
        text = data["choices"][0]["message"]["content"].strip()
        gen.finish(text, data.get("usage"))
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        raise LLMError(f"模型没有返回 JSON 数组：{text[:200]}")
    try:
        result = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"模型输出的 JSON 数组不合法：{exc.msg}；开头：{text[:80]}") from exc
    if not isinstance(result, list):
        raise LLMError(f"模型返回的不是数组：{text[:200]}")
    return result
