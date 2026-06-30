"""
Admin 端点 — 健康检查、统计、缓存管理
"""

import time
import logging
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from app.providers.ollama_provider import ollama_provider
from app.middleware.circuit_breaker import get_circuit_breaker
from app.cache.semantic_cache import clear_cache, get_cache_stats
from app.observability.metrics import (
    gateway_requests_total,
    gateway_request_duration_seconds,
    gateway_cache_operations_total,
)

logger = logging.getLogger("gateway.admin")

router = APIRouter(prefix="/admin", tags=["admin"])

ADMIN_HTML_PATH = Path(__file__).parent.parent / "static" / "admin.html"


@router.get("", response_class=HTMLResponse)
async def admin_dashboard():
    """管理后台 Web UI"""
    return ADMIN_HTML_PATH.read_text(encoding="utf-8")


# 请求统计（内存中，重启归零）
_stats = {
    "total_requests": 0,
    "cache_hits": 0,
    "tier_distribution": {1: 0, 2: 0, 3: 0},
    "model_usage": {},
    "total_latency_ms": 0,
    "started_at": time.time(),
}


def record_request(tier: int, model: str, latency_ms: int, cache_hit: bool = False):
    """记录请求统计（由 chat_completions 调用）"""
    _stats["total_requests"] += 1
    _stats["total_latency_ms"] += latency_ms
    if cache_hit:
        _stats["cache_hits"] += 1
    if tier in _stats["tier_distribution"]:
        _stats["tier_distribution"][tier] += 1
    _stats["model_usage"][model] = _stats["model_usage"].get(model, 0) + 1

    # Prometheus 指标
    status = "cache_hit" if cache_hit else "success"
    gateway_requests_total.labels(tier=str(tier), model=model, status=status).inc()
    gateway_request_duration_seconds.labels(model=model).observe(latency_ms / 1000.0)
    if cache_hit:
        gateway_cache_operations_total.labels(result="hit").inc()


@router.get("/stats")
async def get_stats():
    """获取网关使用统计"""
    uptime = time.time() - _stats["started_at"]
    avg_latency = (
        _stats["total_latency_ms"] / _stats["total_requests"]
        if _stats["total_requests"] > 0
        else 0
    )
    cache_hit_rate = (
        _stats["cache_hits"] / _stats["total_requests"] * 100
        if _stats["total_requests"] > 0
        else 0
    )

    return {
        "uptime_seconds": round(uptime),
        "total_requests": _stats["total_requests"],
        "cache_hits": _stats["cache_hits"],
        "cache_hit_rate": f"{cache_hit_rate:.1f}%",
        "avg_latency_ms": round(avg_latency),
        "tier_distribution": _stats["tier_distribution"],
        "model_usage": _stats["model_usage"],
    }


@router.get("/circuit-breakers")
async def get_circuit_breaker_states():
    """查看所有模型的熔断器状态"""
    cb = await get_circuit_breaker()
    states = await cb.get_all_states()
    return {"circuit_breakers": states}


@router.post("/cache/clear")
async def flush_cache():
    """清空语义缓存"""
    result = await clear_cache()
    return result


@router.get("/cache/stats")
async def cache_statistics():
    """查看语义缓存统计"""
    return get_cache_stats()
