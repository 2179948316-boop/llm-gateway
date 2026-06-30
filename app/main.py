"""
LLM 应用网关 — FastAPI 入口

统一模型路由中间件：根据请求复杂度自动路由到不同模型，
支持 Ollama 本地模型 + DeepSeek 云端 API。
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.providers.ollama_provider import ollama_provider
from app.middleware.auth import auth_middleware
from app.routes import chat_completions, models, admin
from app.observability.metrics import metrics_router, gateway_active_requests

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-24s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("gateway")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    settings = get_settings()
    logger.info("=" * 60)
    logger.info("  LLM Gateway Starting")
    logger.info(f"  Ollama:  {settings.ollama_base_url}")
    logger.info(f"  Models:  {settings.ollama_model_light} / {settings.ollama_model_medium} / {settings.deepseek_model}")
    logger.info(f"  Port:    {settings.gateway_port}")
    logger.info("=" * 60)

    # 检查 Ollama 连通性
    if await ollama_provider.is_available():
        available = await ollama_provider.list_models()
        names = [m["name"] for m in available]
        logger.info(f"  Ollama connected. Available: {names}")
    else:
        logger.warning(f"  Ollama NOT reachable at {settings.ollama_base_url}")

    logger.info("=" * 60)

    yield

    logger.info("LLM Gateway shutting down")


app = FastAPI(
    title="LLM Application Gateway",
    description="多模型路由中间件 — 根据复杂度自动路由到最佳模型",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def metrics_middleware(request, call_next):
    """活跃请求计数"""
    if request.url.path.startswith("/v1/"):
        gateway_active_requests.inc()
        try:
            response = await call_next(request)
            return response
        finally:
            gateway_active_requests.dec()
    return await call_next(request)


@app.middleware("http")
async def api_auth(request, call_next):
    return await auth_middleware(request, call_next)


# 路由注册
app.include_router(chat_completions.router)
app.include_router(models.router)
app.include_router(admin.router)
app.include_router(metrics_router)


@app.get("/health")
async def health_check():
    """健康检查"""
    ollama_ok = await ollama_provider.is_available()
    return {
        "status": "ok" if ollama_ok else "degraded",
        "ollama": "connected" if ollama_ok else "disconnected",
        "gateway": "running",
    }
