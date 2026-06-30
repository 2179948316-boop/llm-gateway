"""
熔断器 (Circuit Breaker)

每个模型独立维护熔断状态：
  CLOSED    → 正常工作，失败计数
  OPEN      → 快速失败，所有请求直接走 fallback
  HALF_OPEN → 探测模式，成功 N 次后恢复 CLOSED

使用 Redis Hash 存储状态，跨 worker 共享。
Redis 不可用时降级为内存 dict（单 worker 模式）。
"""

import time
import enum
import logging

import redis.asyncio as aioredis

from app.config import get_settings
from app.observability.metrics import gateway_circuit_breaker_transitions_total

logger = logging.getLogger("gateway.circuit_breaker")


class CircuitState(enum.Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(self, redis_client: aioredis.Redis = None):
        self.redis = redis_client
        settings = get_settings()
        self.failure_threshold = settings.cb_failure_threshold
        self.recovery_timeout = settings.cb_recovery_timeout
        self.half_open_max_calls = settings.cb_half_open_max_calls
        # 内存 fallback（Redis 不可用时用）
        self._memory_state: dict[str, dict] = {}

    def _key(self, model: str) -> str:
        return f"cb:{model}"

    async def get_state(self, model: str) -> CircuitState:
        """获取模型当前熔断状态"""
        if self.redis:
            try:
                key = self._key(model)
                data = await self.redis.hgetall(key)
                if not data:
                    return CircuitState.CLOSED

                state = CircuitState(data.get("state", "closed"))

                if state == CircuitState.OPEN:
                    opened_at = float(data.get("opened_at", 0))
                    if time.time() - opened_at >= self.recovery_timeout:
                        await self.redis.hset(key, mapping={
                            "state": CircuitState.HALF_OPEN.value,
                            "success_count": "0",
                        })
                        gateway_circuit_breaker_transitions_total.labels(
                            model=model, from_state="open", to_state="half_open"
                        ).inc()
                        return CircuitState.HALF_OPEN
                    return CircuitState.OPEN

                return state
            except Exception as e:
                logger.warning(f"Redis error in get_state: {e}")

        # 内存 fallback
        return self._get_memory_state(model)

    async def record_success(self, model: str):
        """记录成功 — 重置或递增 half_open 计数"""
        if self.redis:
            try:
                key = self._key(model)
                state = await self.get_state(model)
                if state == CircuitState.HALF_OPEN:
                    count = int((await self.redis.hget(key, "success_count")) or 0) + 1
                    if count >= self.half_open_max_calls:
                        await self.redis.delete(key)
                        gateway_circuit_breaker_transitions_total.labels(
                            model=model, from_state="half_open", to_state="closed"
                        ).inc()
                    else:
                        await self.redis.hset(key, "success_count", str(count))
                else:
                    await self.redis.delete(key)
                return
            except Exception as e:
                logger.warning(f"Redis error in record_success: {e}")

        self._memory_record_success(model)

    async def record_failure(self, model: str):
        """记录失败 — 达到阈值时打开熔断器"""
        if self.redis:
            try:
                key = self._key(model)
                now = time.time()
                data = await self.redis.hgetall(key)

                failure_start = float(data.get("failure_start", 0))

                # 60秒窗口外重置
                if now - failure_start > 60:
                    failure_count = 1
                    failure_start = now
                else:
                    failure_count = int(data.get("failure_count", 0)) + 1

                if failure_count >= self.failure_threshold:
                    await self.redis.hset(key, mapping={
                        "state": CircuitState.OPEN.value,
                        "opened_at": str(now),
                        "failure_count": str(failure_count),
                        "failure_start": str(failure_start),
                    })
                    gateway_circuit_breaker_transitions_total.labels(
                        model=model, from_state="closed", to_state="open"
                    ).inc()
                    logger.warning(
                        f"Circuit OPEN for {model} after {failure_count} failures"
                    )
                else:
                    await self.redis.hset(key, mapping={
                        "state": CircuitState.CLOSED.value,
                        "failure_count": str(failure_count),
                        "failure_start": str(failure_start),
                    })
                return
            except Exception as e:
                logger.warning(f"Redis error in record_failure: {e}")

        self._memory_record_failure(model)

    async def get_all_states(self) -> dict[str, str]:
        """获取所有模型的熔断状态（admin 端点用）"""
        from app.router.model_tier import get_all_model_names
        result = {}
        for model in get_all_model_names():
            if model == "auto":
                continue
            state = await self.get_state(model)
            result[model] = state.value
        return result

    # ---- 内存 fallback 方法 ----

    def _get_memory_state(self, model: str) -> CircuitState:
        data = self._memory_state.get(model)
        if not data:
            return CircuitState.CLOSED
        state = data.get("state", CircuitState.CLOSED)
        if state == CircuitState.OPEN:
            if time.time() - data.get("opened_at", 0) >= self.recovery_timeout:
                data["state"] = CircuitState.HALF_OPEN
                data["success_count"] = 0
                gateway_circuit_breaker_transitions_total.labels(
                    model=model, from_state="open", to_state="half_open"
                ).inc()
                return CircuitState.HALF_OPEN
            return CircuitState.OPEN
        return state

    def _memory_record_success(self, model: str):
        state = self._get_memory_state(model)
        if state == CircuitState.HALF_OPEN:
            data = self._memory_state.get(model, {})
            count = data.get("success_count", 0) + 1
            if count >= self.half_open_max_calls:
                self._memory_state.pop(model, None)
                gateway_circuit_breaker_transitions_total.labels(
                    model=model, from_state="half_open", to_state="closed"
                ).inc()
            else:
                data["success_count"] = count
                self._memory_state[model] = data
        else:
            self._memory_state.pop(model, None)

    def _memory_record_failure(self, model: str):
        now = time.time()
        data = self._memory_state.get(model, {})
        failure_start = data.get("failure_start", 0)
        if now - failure_start > 60:
            failure_count = 1
            failure_start = now
        else:
            failure_count = data.get("failure_count", 0) + 1

        if failure_count >= self.failure_threshold:
            self._memory_state[model] = {
                "state": CircuitState.OPEN,
                "opened_at": now,
                "failure_count": failure_count,
                "failure_start": failure_start,
            }
            gateway_circuit_breaker_transitions_total.labels(
                model=model, from_state="closed", to_state="open"
            ).inc()
            logger.warning(f"Circuit OPEN (memory) for {model}")
        else:
            self._memory_state[model] = {
                "state": CircuitState.CLOSED,
                "failure_count": failure_count,
                "failure_start": failure_start,
            }


# 全局实例（懒初始化）
_circuit_breaker: CircuitBreaker = None


async def get_circuit_breaker() -> CircuitBreaker:
    global _circuit_breaker
    if _circuit_breaker is None:
        settings = get_settings()
        try:
            redis_client = aioredis.from_url(settings.redis_url, decode_responses=True)
            await redis_client.ping()
            _circuit_breaker = CircuitBreaker(redis_client)
            logger.info("Circuit breaker using Redis")
        except Exception:
            _circuit_breaker = CircuitBreaker(redis_client=None)
            logger.info("Circuit breaker using memory fallback (Redis unavailable)")
    return _circuit_breaker
