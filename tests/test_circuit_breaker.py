"""
测试三态熔断器 — app/middleware/circuit_breaker.py

使用 FakeRedis 和 Memory fallback 双路径参数化测试。
"""
import pytest
from unittest.mock import patch

from app.middleware.circuit_breaker import CircuitBreaker, CircuitState


pytestmark = pytest.mark.asyncio


@pytest.fixture
def redis_cb(fake_redis):
    """Redis 后端的熔断器"""
    return CircuitBreaker(redis_client=fake_redis)


@pytest.fixture
def memory_cb():
    """Memory fallback 熔断器"""
    return CircuitBreaker(redis_client=None)


# ============================================================
# 初始状态
# ============================================================


class TestInitialState:
    async def test_new_model_is_closed_redis(self, redis_cb):
        state = await redis_cb.get_state("test-model")
        assert state == CircuitState.CLOSED

    async def test_new_model_is_closed_memory(self, memory_cb):
        state = await memory_cb.get_state("test-model")
        assert state == CircuitState.CLOSED


# ============================================================
# CLOSED → OPEN
# ============================================================


class TestClosedToOpen:
    async def test_single_failure_stays_closed_redis(self, redis_cb):
        await redis_cb.record_failure("model-a")
        state = await redis_cb.get_state("model-a")
        assert state == CircuitState.CLOSED

    async def test_single_failure_stays_closed_memory(self, memory_cb):
        await memory_cb.record_failure("model-a")
        state = await memory_cb.get_state("model-a")
        assert state == CircuitState.CLOSED

    async def test_failures_below_threshold_stay_closed(self, redis_cb):
        # threshold=3, 2 次失败仍然 CLOSED
        await redis_cb.record_failure("model-a")
        await redis_cb.record_failure("model-a")
        state = await redis_cb.get_state("model-a")
        assert state == CircuitState.CLOSED

    async def test_failures_reach_threshold_opens_redis(self, redis_cb):
        for _ in range(3):
            await redis_cb.record_failure("model-a")
        state = await redis_cb.get_state("model-a")
        assert state == CircuitState.OPEN

    async def test_failures_reach_threshold_opens_memory(self, memory_cb):
        for _ in range(3):
            await memory_cb.record_failure("model-a")
        state = await memory_cb.get_state("model-a")
        assert state == CircuitState.OPEN

    async def test_failure_window_reset(self, redis_cb):
        """60 秒窗口外的失败应该重置计数"""
        base_time = 1000000.0
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            await redis_cb.record_failure("model-a")
            await redis_cb.record_failure("model-a")
        # 61 秒后，窗口重置
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 61):
            await redis_cb.record_failure("model-a")
            state = await redis_cb.get_state("model-a")
            # 只有 1 次在新窗口内，应该 CLOSED
            assert state == CircuitState.CLOSED


# ============================================================
# OPEN 行为
# ============================================================


class TestOpenBehavior:
    async def test_open_before_recovery_timeout(self, redis_cb):
        base_time = 1000000.0
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            for _ in range(3):
                await redis_cb.record_failure("model-a")
        # 1 秒后（未到恢复时间）
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 1):
            state = await redis_cb.get_state("model-a")
            assert state == CircuitState.OPEN

    async def test_open_after_recovery_timeout_to_half_open_redis(self, redis_cb):
        base_time = 1000000.0
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            for _ in range(3):
                await redis_cb.record_failure("model-a")
        # recovery_timeout=2 秒后
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 3):
            state = await redis_cb.get_state("model-a")
            assert state == CircuitState.HALF_OPEN

    async def test_open_after_recovery_timeout_to_half_open_memory(self, memory_cb):
        base_time = 1000000.0
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            for _ in range(3):
                await memory_cb.record_failure("model-a")
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 3):
            state = await memory_cb.get_state("model-a")
            assert state == CircuitState.HALF_OPEN


# ============================================================
# HALF_OPEN → CLOSED 恢复
# ============================================================


class TestHalfOpenToClosed:
    async def test_success_in_half_open_increments_count(self, redis_cb):
        base_time = 1000000.0
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            for _ in range(3):
                await redis_cb.record_failure("model-a")
        # 进入 HALF_OPEN
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 3):
            await redis_cb.get_state("model-a")  # 触发 OPEN→HALF_OPEN
            # 第一次成功
            await redis_cb.record_success("model-a")
            state = await redis_cb.get_state("model-a")
            assert state == CircuitState.HALF_OPEN  # 还差一次

    async def test_half_open_max_calls_reaches_closed_redis(self, redis_cb):
        base_time = 1000000.0
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            for _ in range(3):
                await redis_cb.record_failure("model-a")
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 3):
            await redis_cb.get_state("model-a")  # HALF_OPEN
            await redis_cb.record_success("model-a")  # 1/2
            await redis_cb.record_success("model-a")  # 2/2 → CLOSED
            state = await redis_cb.get_state("model-a")
            assert state == CircuitState.CLOSED

    async def test_half_open_max_calls_reaches_closed_memory(self, memory_cb):
        base_time = 1000000.0
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            for _ in range(3):
                await memory_cb.record_failure("model-a")
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 3):
            await memory_cb.get_state("model-a")  # HALF_OPEN
            await memory_cb.record_success("model-a")  # 1/2
            await memory_cb.record_success("model-a")  # 2/2 → CLOSED
            state = await memory_cb.get_state("model-a")
            assert state == CircuitState.CLOSED


# ============================================================
# HALF_OPEN 失败
# ============================================================


class TestHalfOpenFailure:
    async def test_failure_in_half_open_reopens_redis(self, redis_cb):
        base_time = 1000000.0
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            for _ in range(3):
                await redis_cb.record_failure("model-a")
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 3):
            await redis_cb.get_state("model-a")  # HALF_OPEN
            await redis_cb.record_failure("model-a")  # 失败 → 重新 OPEN
            state = await redis_cb.get_state("model-a")
            assert state == CircuitState.OPEN


# ============================================================
# record_success in CLOSED
# ============================================================


class TestSuccessInClosed:
    async def test_success_in_closed_clears_state_redis(self, redis_cb):
        await redis_cb.record_failure("model-a")
        await redis_cb.record_failure("model-a")  # 2 failures, still CLOSED
        await redis_cb.record_success("model-a")   # 应该重置
        state = await redis_cb.get_state("model-a")
        assert state == CircuitState.CLOSED

    async def test_success_in_closed_clears_state_memory(self, memory_cb):
        await memory_cb.record_failure("model-a")
        await memory_cb.record_failure("model-a")
        await memory_cb.record_success("model-a")
        state = await memory_cb.get_state("model-a")
        assert state == CircuitState.CLOSED


# ============================================================
# Memory fallback 完整周期
# ============================================================


class TestMemoryFullCycle:
    async def test_full_cycle_memory(self, memory_cb):
        """完整周期: CLOSED → OPEN → HALF_OPEN → CLOSED"""
        base_time = 1000000.0
        # CLOSED → OPEN
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time):
            for _ in range(3):
                await memory_cb.record_failure("model-a")
            assert await memory_cb.get_state("model-a") == CircuitState.OPEN

        # OPEN → HALF_OPEN
        with patch("app.middleware.circuit_breaker.time.time", return_value=base_time + 3):
            assert await memory_cb.get_state("model-a") == CircuitState.HALF_OPEN
            # HALF_OPEN → CLOSED
            await memory_cb.record_success("model-a")
            await memory_cb.record_success("model-a")
            assert await memory_cb.get_state("model-a") == CircuitState.CLOSED

    async def test_memory_state_dict_populated(self, memory_cb):
        await memory_cb.record_failure("model-a")
        assert "model-a" in memory_cb._memory_state


# ============================================================
# Redis 错误降级
# ============================================================


class TestRedisErrorFallback:
    async def test_redis_error_in_get_state_falls_back(self, fake_redis):
        from unittest.mock import AsyncMock
        cb = CircuitBreaker(redis_client=fake_redis)
        fake_redis.hgetall = AsyncMock(side_effect=ConnectionError("simulated"))
        # 应该不报错，返回内存 fallback 结果
        state = await cb.get_state("model-a")
        assert state == CircuitState.CLOSED

    async def test_redis_error_in_record_failure_falls_back(self, fake_redis):
        from unittest.mock import AsyncMock
        cb = CircuitBreaker(redis_client=fake_redis)
        fake_redis.hgetall = AsyncMock(side_effect=ConnectionError("simulated"))
        # 应该不报错，使用内存 fallback
        await cb.record_failure("model-a")
        assert "model-a" in cb._memory_state


# ============================================================
# get_all_states
# ============================================================


class TestGetAllStates:
    async def test_returns_dict(self, redis_cb):
        states = await redis_cb.get_all_states()
        assert isinstance(states, dict)
        # 所有值都应该是有效的 state string
        for model, state_str in states.items():
            assert state_str in ("closed", "open", "half_open")

    async def test_skips_auto(self, redis_cb):
        states = await redis_cb.get_all_states()
        assert "auto" not in states
