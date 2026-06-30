"""
核心路由端点: POST /v1/chat/completions

这是网关的心脏 — 接收 OpenAI 兼容请求，经过路由决策，转发到对应模型，
再将响应转换为 OpenAI 格式返回给客户端。
"""

import asyncio
import json
import time
import uuid
import logging
from typing import AsyncGenerator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse, JSONResponse

from app.schemas.chat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatMessage,
    DeltaMessage,
    GatewayInfo,
    ChatCompletionUsage,
)
from app.router.model_tier import route_request, get_tiers, get_fallback_chain
from app.providers.ollama_provider import ollama_provider
from app.providers.base import ProviderError, CircuitBreakerOpenError
from app.middleware.rate_limiter import get_rate_limiter
from app.middleware.circuit_breaker import get_circuit_breaker, CircuitState
from app.cache.semantic_cache import cache_lookup, cache_store
from app.routes.admin import record_request

logger = logging.getLogger("gateway.chat")

router = APIRouter()


def _generate_id() -> str:
    return f"gw-{uuid.uuid4().hex[:12]}"


def _estimate_tokens(text: str) -> int:
    """粗略估算 token 数（中文字符≈1.5 token，英文≈0.75 token/word）"""
    return max(1, len(text) // 2)


def _messages_to_dicts(messages: list[ChatMessage]) -> list[dict]:
    """Pydantic 模型转回 dict（给 provider 用）"""
    return [{"role": m.role, "content": m.content} for m in messages]


async def _stream_ollama_to_openai(
    ollama_stream, request_id: str, model_name: str, gateway_info: GatewayInfo
) -> AsyncGenerator[str, None]:
    """将 Ollama NDJSON 流转换为 OpenAI SSE 格式"""

    # 第一个 chunk 包含 role
    first_chunk = ChatCompletionChunk(
        id=request_id,
        model=model_name,
        choices=[ChatCompletionChunkChoice(
            index=0,
            delta=DeltaMessage(role="assistant"),
        )],
    )
    yield f"data: {first_chunk.model_dump_json()}\n\n"

    # 流式内容块
    async for content in ollama_stream:
        chunk = ChatCompletionChunk(
            id=request_id,
            model=model_name,
            choices=[ChatCompletionChunkChoice(
                index=0,
                delta=DeltaMessage(content=content),
            )],
        )
        yield f"data: {chunk.model_dump_json()}\n\n"

    # 结束 chunk — 附带 gateway 信息
    done_chunk = ChatCompletionChunk(
        id=request_id,
        model=model_name,
        choices=[ChatCompletionChunkChoice(
            index=0,
            delta=DeltaMessage(),
            finish_reason="stop",
        )],
        gateway=gateway_info,
    )
    yield f"data: {done_chunk.model_dump_json()}\n\n"
    yield "data: [DONE]\n\n"


async def _call_provider_complete(provider_name: str, model_name: str, messages: list[dict],
                                options: dict) -> str:
    """非流式调用 provider，返回完整文本"""
    if provider_name == "ollama":
        return await ollama_provider.chat_complete(model_name, messages, options)
    elif provider_name == "deepseek_cloud":
        from app.providers.deepseek_cloud import deepseek_provider
        return await deepseek_provider.chat_complete(model_name, messages, options)
    else:
        raise ProviderError(f"Unknown provider: {provider_name}")


async def _call_provider_stream(provider_name: str, model_name: str, messages: list[dict],
                                options: dict):
    """流式调用 provider，返回 async generator（注意：不是 await，是 async for 消费）"""
    if provider_name == "ollama":
        return ollama_provider.chat_stream(model_name, messages, options)
    elif provider_name == "deepseek_cloud":
        from app.providers.deepseek_cloud import deepseek_provider
        return deepseek_provider.chat_stream(model_name, messages, options)
    else:
        raise ProviderError(f"Unknown provider: {provider_name}")


@router.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, raw_request: Request):
    """OpenAI 兼容的聊天补全端点"""
    start_time = time.time()
    request_id = _generate_id()

    # ---- 限流检查 ----
    api_key = getattr(request.state, "api_key", None) if hasattr(request, "state") else None
    if api_key:
        limiter = await get_rate_limiter()
        allowed, info = await limiter.check(api_key)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "message": f"Rate limit exceeded ({info.get('limit', 'unknown')}). Retry after {info.get('retry_after', 60)}s.",
                        "type": "rate_limit_error",
                    }
                },
                headers={
                    "Retry-After": str(info.get("retry_after", 60)),
                    "X-RateLimit-Limit": str(info.get("limit", "")),
                },
            )

    messages_dicts = _messages_to_dicts(request.messages)

    # ---- 语义缓存查询（仅非流式） ----
    cache_hit = False
    if not request.stream:
        cached = await cache_lookup(messages_dicts)
        if cached:
            cache_hit = True
            latency_ms = int((time.time() - start_time) * 1000)

            prompt_text = " ".join(
                m.get("content", "") if isinstance(m.get("content"), str) else ""
                for m in messages_dicts
            )
            prompt_tokens = _estimate_tokens(prompt_text)
            completion_tokens = _estimate_tokens(cached["response"])

            response = ChatCompletionResponse(
                id=request_id,
                model=cached["model"],
                choices=[ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=cached["response"]),
                    finish_reason="stop",
                )],
                usage=ChatCompletionUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
                gateway=GatewayInfo(
                    routed_model=cached["model"],
                    complexity_score=-1,
                    tier=cached["tier"],
                    cache_hit=True,
                    latency_ms=latency_ms,
                ),
            )
            logger.info(f"[{request_id}] Cache HIT | model={cached['model']} | sim={cached.get('similarity', 0):.3f}")
            record_request(cached["tier"], cached["model"], latency_ms, cache_hit=True)
            return response.model_dump()

    # ---- 路由决策 ----
    route = route_request(
        messages=messages_dicts,
        requested_model=request.model,
        force_tier=request.force_tier,
    )

    logger.info(f"[{request_id}] Route: {route.reason} | stream={request.stream}")

    # ---- 构建 provider options ----
    options = {}
    if request.temperature is not None:
        options["temperature"] = request.temperature
    if request.max_tokens is not None:
        options["num_predict"] = request.max_tokens
    if request.top_p is not None:
        options["top_p"] = request.top_p

    # ---- 尝试目标模型 + fallback 链 ----
    tiers = get_tiers()
    fallback_chain = get_fallback_chain(route.tier) if route.tier > 0 else [route.tier]

    # 如果是指定模型，不走 fallback
    if request.model and request.model != "auto":
        fallback_chain = [route.tier]

    final_model = route.model_name
    final_provider = route.provider
    final_tier = route.tier
    response_text = ""

    # ---- 获取熔断器实例 ----
    cb = await get_circuit_breaker()

    for attempt_tier in fallback_chain:
        tier_info = tiers.get(attempt_tier)
        if not tier_info:
            continue

        # ---- 熔断器检查 ----
        cb_state = await cb.get_state(tier_info.model_name)
        if cb_state == CircuitState.OPEN:
            logger.warning(
                f"[{request_id}] Circuit OPEN for {tier_info.model_name}, skipping to fallback"
            )
            continue

        try:
            if request.stream:
                # 流式: 返回 StreamingResponse
                stream = await _call_provider_stream(
                    tier_info.provider, tier_info.model_name,
                    messages_dicts, options
                )

                latency_ms = int((time.time() - start_time) * 1000)
                gateway_info = GatewayInfo(
                    routed_model=tier_info.model_name,
                    complexity_score=route.complexity_score,
                    tier=attempt_tier,
                    latency_ms=latency_ms,
                )

                # 流式成功 → 记录熔断器成功（在 generator 消费后异步记录）
                await cb.record_success(tier_info.model_name)
                record_request(attempt_tier, tier_info.model_name, latency_ms)

                return StreamingResponse(
                    _stream_ollama_to_openai(
                        stream, request_id, tier_info.model_name, gateway_info
                    ),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )
            else:
                # 非流式
                response_text = await _call_provider_complete(
                    tier_info.provider, tier_info.model_name,
                    messages_dicts, options
                )
                # 成功 → 记录熔断器
                await cb.record_success(tier_info.model_name)
                final_model = tier_info.model_name
                final_provider = tier_info.provider
                final_tier = attempt_tier
                break

        except ProviderError as e:
            logger.warning(
                f"[{request_id}] Provider error for {tier_info.model_name}: {e}"
            )
            await cb.record_failure(tier_info.model_name)
            continue
        except Exception as e:
            logger.error(
                f"[{request_id}] Unexpected error for {tier_info.model_name}: {e}"
            )
            await cb.record_failure(tier_info.model_name)
            continue

    # ---- 非流式响应 ----
    if not request.stream:
        if not response_text:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": "All models are unavailable",
                        "type": "service_unavailable",
                    }
                },
            )

        latency_ms = int((time.time() - start_time) * 1000)

        # 估算 token
        prompt_text = " ".join(m.get("content", "") if isinstance(m.get("content"), str) else "" for m in messages_dicts)
        prompt_tokens = _estimate_tokens(prompt_text)
        completion_tokens = _estimate_tokens(response_text)

        response = ChatCompletionResponse(
            id=request_id,
            model=final_model,
            choices=[ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=response_text),
                finish_reason="stop",
            )],
            usage=ChatCompletionUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            gateway=GatewayInfo(
                routed_model=final_model,
                complexity_score=route.complexity_score,
                tier=final_tier,
                latency_ms=latency_ms,
            ),
        )

        # ---- 记录统计 + Prometheus ----
        record_request(final_tier, final_model, latency_ms)

        # ---- 存入语义缓存（异步，不阻塞响应） ----
        try:
            asyncio.create_task(
                cache_store(messages_dicts, response_text, final_model, final_tier)
            )
        except Exception:
            pass

        return response.model_dump()
