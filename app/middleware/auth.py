"""
API Key 认证中间件

从 Authorization: Bearer <key> 或 ?api_key=<key> 中提取 API Key，
验证是否在允许列表中。验证失败返回 401。
"""

import logging
from fastapi import Request
from fastapi.responses import JSONResponse

from app.config import get_settings

logger = logging.getLogger("gateway.auth")


def extract_api_key(request: Request) -> str:
    """从请求中提取 API Key"""
    # 1. Authorization: Bearer <key>
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:].strip()

    # 2. Query parameter ?api_key=<key>
    api_key = request.query_params.get("api_key", "")
    if api_key:
        return api_key.strip()

    return ""


async def verify_api_key(request: Request) -> tuple[bool, str]:
    """验证 API Key，返回 (is_valid, api_key)"""
    settings = get_settings()
    api_key = extract_api_key(request)

    if not api_key:
        return False, ""

    if api_key in settings.api_key_list:
        return True, api_key

    return False, api_key


async def auth_middleware(request: Request, call_next):
    """FastAPI 中间件：验证 API Key"""
    # 跳过非 API 端点
    path = request.url.path
    if path in ("/health", "/docs", "/openapi.json", "/redoc", "/metrics") or path.startswith("/admin"):
        return await call_next(request)

    # /v1/ 开头的 API 端点需要认证
    if path.startswith("/v1/"):
        is_valid, api_key = await verify_api_key(request)
        if not is_valid:
            if not api_key:
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": {
                            "message": "Missing API key. Use Authorization: Bearer <key> or ?api_key=<key>",
                            "type": "authentication_error",
                        }
                    },
                )
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "message": f"Invalid API key: {api_key[:8]}...",
                        "type": "authentication_error",
                    }
                },
            )
        # 将 api_key 附加到 request state，供后续限流使用
        request.state.api_key = api_key

    return await call_next(request)
