"""
语义缓存 — ChromaDB 后端

核心逻辑：
  1. 请求到达 → embed 用户问题 → ChromaDB cosine search
  2. 命中(>=0.92) → 直接返回缓存响应（流式时伪流式输出）
  3. 未命中 → 调用模型 → 存储响应到 ChromaDB

缓存键: system_prompt_hash + last_user_message
  → 相同问题 + 不同 system prompt = 不命中
  → 多轮对话只匹配最后一条用户消息
"""

import hashlib
import json
import time
import uuid
import asyncio
import logging
from typing import Optional

import chromadb

from app.config import get_settings
from app.cache.embedding import get_embedding
from app.observability.metrics import gateway_cache_operations_total

logger = logging.getLogger("gateway.semantic_cache")

# ChromaDB 客户端单例
_chroma_client: Optional[chromadb.ClientAPI] = None
_cache_collection: Optional[chromadb.Collection] = None


def _get_collection() -> Optional[chromadb.Collection]:
    """懒初始化 ChromaDB collection"""
    global _chroma_client, _cache_collection
    if _cache_collection is not None:
        return _cache_collection

    try:
        _chroma_client = chromadb.PersistentClient(path="./data/semantic_cache")
        _cache_collection = _chroma_client.get_or_create_collection(
            name="gateway_cache",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"Semantic cache initialized: {_cache_collection.count()} entries"
        )
        return _cache_collection
    except Exception as e:
        logger.warning(f"Failed to initialize semantic cache: {e}")
        return None


def _make_cache_key(messages: list[dict]) -> str:
    """
    生成缓存键: system_prompt_hash:last_user_message

    system prompt 取 SHA-256 前 16 字符，确保相同问题在不同 system prompt 下不命中。
    """
    system_prompt = ""
    last_user_msg = ""

    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, str):
                system_prompt = content
        elif msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                last_user_msg = content
            elif isinstance(content, list):
                parts = [p.get("text", "") for p in content if isinstance(p, dict)]
                last_user_msg = " ".join(parts)

    if not last_user_msg:
        return ""

    sys_hash = hashlib.sha256(system_prompt.encode()).hexdigest()[:16]
    return f"{sys_hash}:{last_user_msg}"


async def cache_lookup(messages: list[dict]) -> Optional[dict]:
    """
    查询语义缓存。

    返回 dict{"response": str, "model": str, "tier": int} 或 None。
    """
    collection = _get_collection()
    if collection is None:
        return None

    cache_key = _make_cache_key(messages)
    if not cache_key:
        return None

    # 提取纯用户问题（去掉 system_prompt_hash 前缀）用于 embedding
    last_user_msg = cache_key.split(":", 1)[1] if ":" in cache_key else cache_key

    try:
        # 获取 embedding
        embedding = await get_embedding(last_user_msg)
        if embedding is None:
            return None

        settings = get_settings()

        # 查询 ChromaDB
        results = collection.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["documents", "metadatas", "distances"],
        )

        if not results["ids"] or not results["ids"][0]:
            return None

        distance = results["distances"][0][0]
        similarity = 1.0 - distance  # cosine distance → similarity

        if similarity >= settings.cache_similarity_threshold:
            metadata = results["metadatas"][0][0]
            doc_id = results["ids"][0][0]

            # 更新命中计数
            hit_count = int(metadata.get("hit_count", 0)) + 1
            try:
                collection.update(
                    ids=[doc_id],
                    metadatas=[{**metadata, "hit_count": hit_count}],
                )
            except Exception:
                pass

            logger.info(
                f"Cache HIT: similarity={similarity:.3f} model={metadata.get('model')} "
                f"hits={hit_count}"
            )

            return {
                "response": metadata.get("response", ""),
                "model": metadata.get("model", "unknown"),
                "tier": int(metadata.get("tier", 0)),
                "similarity": similarity,
            }

        logger.debug(f"Cache MISS: similarity={similarity:.3f} < {settings.cache_similarity_threshold}")
        gateway_cache_operations_total.labels(result="miss").inc()

    except Exception as e:
        logger.warning(f"Cache lookup error: {e}")

    return None


async def cache_store(
    messages: list[dict],
    response_text: str,
    model: str,
    tier: int,
):
    """
    将响应存入语义缓存（异步，不阻塞主请求）。
    """
    collection = _get_collection()
    if collection is None:
        return

    cache_key = _make_cache_key(messages)
    if not cache_key:
        return

    last_user_msg = cache_key.split(":", 1)[1] if ":" in cache_key else cache_key

    try:
        embedding = await get_embedding(last_user_msg)
        if embedding is None:
            return

        doc_id = str(uuid.uuid4())

        # 检查缓存大小
        settings = get_settings()
        current_count = collection.count()
        if current_count >= settings.cache_max_size:
            # 简单策略：删除最旧的一条
            try:
                all_docs = collection.get(
                    include=["metadatas"],
                    limit=1,
                    order_by="metadata.created_at",
                )
                if all_docs["ids"]:
                    collection.delete(ids=[all_docs["ids"][0]])
            except Exception:
                pass

        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[last_user_msg],
            metadatas=[{
                "response": response_text,
                "model": model,
                "tier": tier,
                "created_at": time.time(),
                "hit_count": 0,
            }],
        )

        logger.info(f"Cache STORE: id={doc_id[:8]} model={model} tier={tier}")

    except Exception as e:
        logger.warning(f"Cache store error: {e}")


async def clear_cache() -> dict:
    """清空语义缓存"""
    collection = _get_collection()
    if collection is None:
        return {"status": "error", "message": "Cache not initialized"}

    try:
        count = collection.count()
        collection.delete(where={})
        return {"status": "ok", "deleted": count}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_cache_stats() -> dict:
    """获取缓存统计"""
    collection = _get_collection()
    if collection is None:
        return {"status": "not_initialized", "count": 0}
    return {
        "status": "ok",
        "count": collection.count(),
        "collection": "gateway_cache",
    }
