"""
Redis 滑动窗口限流器

使用 Redis Sorted Set 实现真滑动窗口（非近似计数）：
  - 每个请求以 (timestamp, unique_id) 为 member，score=timestamp
  - 查询时先 ZREMRANGEBYSCORE 清除过期条目，再 ZCARD 计数
  - 支持分钟级(RPM)和小时级(RPH)双窗口

Redis 不可用时静默放行（优雅降级）。
"""

import time
import uuid
import logging

import redis.asyncio as aioredis

from app.config import get_settings

logger = logging.getLogger("gateway.rate_limiter")


class SlidingWindowRateLimiter:
    def __init__(self, redis_client: aioredis.Redis):
        self.redis = redis_client
        settings = get_settings()
        self.rpm_limit = settings.rate_limit_rpm
        self.rph_limit = settings.rate_limit_rph

    async def check(self, api_key: str) -> tuple[bool, dict]:
        """
        检查是否允许请求通过。

        返回 (allowed, info):
          - allowed: True 表示放行, False 表示限流
          - info: 包含 remaining_minute, remaining_hour 或 retry_after, limit
        """
        now = time.time()
        minute_key = f"ratelimit:{api_key}:1m"
        hour_key = f"ratelimit:{api_key}:1h"

        try:
            pipe = self.redis.pipeline()
            # 清除过期条目 + 计数
            pipe.zremrangebyscore(minute_key, 0, now - 60)
            pipe.zcard(minute_key)
            pipe.zremrangebyscore(hour_key, 0, now - 3600)
            pipe.zcard(hour_key)
            results = await pipe.execute()

            minute_count = results[1]
            hour_count = results[3]

            if minute_count >= self.rpm_limit:
                return False, {
                    "retry_after": 60,
                    "limit": "minute",
                    "current": minute_count,
                }

            if hour_count >= self.rph_limit:
                return False, {
                    "retry_after": 3600,
                    "limit": "hour",
                    "current": hour_count,
                }

            # 记录本次请求
            member = f"{now}:{uuid.uuid4().hex[:8]}"
            pipe2 = self.redis.pipeline()
            pipe2.zadd(minute_key, {member: now})
            pipe2.zadd(hour_key, {member: now})
            pipe2.expire(minute_key, 120)
            pipe2.expire(hour_key, 7200)
            await pipe2.execute()

            return True, {
                "remaining_minute": self.rpm_limit - minute_count - 1,
                "remaining_hour": self.rph_limit - hour_count - 1,
                "limit_minute": self.rpm_limit,
                "limit_hour": self.rph_limit,
            }

        except Exception as e:
            # Redis 不可用 → 静默放行
            logger.warning(f"Rate limiter Redis error, allowing request: {e}")
            return True, {
                "remaining_minute": -1,
                "remaining_hour": -1,
                "limit_minute": self.rpm_limit,
                "limit_hour": self.rph_limit,
            }


# Redis 客户端单例（懒初始化）
_redis_client: aioredis.Redis = None
_rate_limiter: SlidingWindowRateLimiter = None


async def get_rate_limiter() -> SlidingWindowRateLimiter:
    global _redis_client, _rate_limiter
    if _rate_limiter is None:
        settings = get_settings()
        try:
            _redis_client = aioredis.from_url(
                settings.redis_url, decode_responses=True
            )
            _rate_limiter = SlidingWindowRateLimiter(_redis_client)
        except Exception as e:
            logger.warning(f"Cannot connect to Redis for rate limiting: {e}")
            # 返回一个总是放行的 dummy limiter
            _rate_limiter = _DummyRateLimiter()
    return _rate_limiter


class _DummyRateLimiter:
    """Redis 不可用时的 fallback — 总是放行"""

    async def check(self, api_key: str) -> tuple[bool, dict]:
        return True, {"remaining_minute": -1, "remaining_hour": -1}
