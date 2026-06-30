"""
Prometheus 指标定义 + /metrics 端点

自定义指标：
  - gateway_requests_total: 请求计数 (tier/model/status)
  - gateway_request_duration_seconds: 请求延迟直方图 (model)
  - gateway_cache_operations_total: 缓存命中/未命中 (result)
  - gateway_circuit_breaker_transitions_total: 熔断器状态转换 (model/from_state/to_state)
  - gateway_active_requests: 活跃请求数
"""

from fastapi import APIRouter
from fastapi.responses import Response
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

# ============================================================
# 指标定义
# ============================================================

gateway_requests_total = Counter(
    "gateway_requests_total",
    "Total requests processed by the gateway",
    ["tier", "model", "status"],
)

gateway_request_duration_seconds = Histogram(
    "gateway_request_duration_seconds",
    "Request latency in seconds",
    ["model"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0],
)

gateway_cache_operations_total = Counter(
    "gateway_cache_operations_total",
    "Semantic cache hit/miss count",
    ["result"],
)

gateway_circuit_breaker_transitions_total = Counter(
    "gateway_circuit_breaker_transitions_total",
    "Circuit breaker state transitions",
    ["model", "from_state", "to_state"],
)

gateway_active_requests = Gauge(
    "gateway_active_requests",
    "Number of requests currently being processed",
)

# ============================================================
# /metrics 端点
# ============================================================

metrics_router = APIRouter()


@metrics_router.get("/metrics")
async def metrics_endpoint():
    """Prometheus 抓取端点"""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
