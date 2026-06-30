"""
Embedding 服务封装 — 使用 Ollama nomic-embed-text

用于语义缓存的向量生成，不走 LLM 路由，直接调用 Ollama /api/embed。
"""

import logging
from typing import Optional

import httpx

from app.config import get_settings

logger = logging.getLogger("gateway.embedding")


async def get_embedding(text: str) -> Optional[list[float]]:
    """获取单条文本的 embedding 向量"""
    settings = get_settings()
    url = f"{settings.ollama_base_url}/api/embed"
    payload = {
        "model": settings.embedding_model,
        "input": text,
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                embeddings = data.get("embeddings", [])
                if embeddings and len(embeddings) > 0:
                    return embeddings[0]
            else:
                logger.warning(f"Embedding API returned {resp.status_code}")
    except Exception as e:
        logger.warning(f"Embedding API error: {e}")

    return None


async def get_embeddings(texts: list[str]) -> Optional[list[list[float]]]:
    """批量获取 embedding 向量"""
    if not texts:
        return []

    settings = get_settings()
    url = f"{settings.ollama_base_url}/api/embed"
    payload = {
        "model": settings.embedding_model,
        "input": texts,
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("embeddings", [])
            else:
                logger.warning(f"Batch embedding API returned {resp.status_code}")
    except Exception as e:
        logger.warning(f"Batch embedding API error: {e}")

    return None
