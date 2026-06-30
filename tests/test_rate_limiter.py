"""
测试滑动窗口限流器 — app/middleware/rate_limiter.py

使用 FakeRedis 替代真实 Redis，mock time.time() 控制时间。
"""
import pytest
from unittest.mock import patch

from app.middleware.rate_limiter import SlidingWindowRateLimiter, _DummyRateLimiter


pytestmark = pytest.mark.asyncio


# ============================================================
# 基本放行/拒绝
# ============================================================


class TestBasicAllowDeny:
    async def test_first_request_allowed(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        allowed, info = await limiter.check("key1")
        assert allowed is True
        assert info["remaining_minute"] == 4  # RPM=5, 5-0-1=4
        assert info["remaining_hour"] == 9   # RPH=10, 10-0-1=9

    async def test_requests_within_rpm_all_allowed(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        for i in range(5):
            allowed, info = await limiter.check("key1")
            assert allowed is True, f"Request {i+1} should be allowed"

    async def test_rpm_exceeded(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        for i in range(5):
            await limiter.check("key1")
        allowed, info = await limiter.check("key1")
        assert allowed is False
        assert info["limit"] == "minute"
        assert info["retry_after"] == 60

    async def test_rph_exceeded(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        base_time = 1000000.0
        # 分 3 批发请求，每批在不同分钟窗口内，每批 < RPM(5)
        # 总计 4+4+2 = 10 条，填满 RPH(10)
        with patch("app.middleware.rate_limiter.time.time", return_value=base_time):
            for i in range(4):
                await limiter.check("key1")
        with patch("app.middleware.rate_limiter.time.time", return_value=base_time + 120):
            for i in range(4):
                await limiter.check("key1")
        with patch("app.middleware.rate_limiter.time.time", return_value=base_time + 240):
            for i in range(2):
                await limiter.check("key1")
        # hour 窗口 10 条，分钟窗口只有 2 条（< 5）
        # 第 11 条被小时窗口拒绝
        with patch("app.middleware.rate_limiter.time.time", return_value=base_time + 241):
            allowed, info = await limiter.check("key1")
            assert allowed is False
            assert info["limit"] == "hour"
            assert info["retry_after"] == 3600


# ============================================================
# 滑动窗口行为
# ============================================================


class TestSlidingWindow:
    async def test_minute_window_resets_after_60s(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        base_time = 1000000.0
        # 填满 5 次
        with patch("app.middleware.rate_limiter.time.time", return_value=base_time):
            for _ in range(5):
                await limiter.check("key1")
        # 确认被限流
        with patch("app.middleware.rate_limiter.time.time", return_value=base_time + 30):
            allowed, _ = await limiter.check("key1")
            assert allowed is False
        # 60 秒后窗口重置
        with patch("app.middleware.rate_limiter.time.time", return_value=base_time + 61):
            allowed, _ = await limiter.check("key1")
            assert allowed is True

    async def test_hour_window_resets_after_3600s(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        base_time = 1000000.0
        # 填满 hour 窗口
        for i in range(10):
            t = base_time + i * 61  # 每次间隔 61 秒，避免分钟窗口冲突
            with patch("app.middleware.rate_limiter.time.time", return_value=t):
                await limiter.check("key1")
        # 第 11 次被拒
        t = base_time + 10 * 61
        with patch("app.middleware.rate_limiter.time.time", return_value=t):
            allowed, _ = await limiter.check("key1")
            assert allowed is False
        # 3600 秒后第一条记录的窗口过期
        t = base_time + 3601
        with patch("app.middleware.rate_limiter.time.time", return_value=t):
            allowed, _ = await limiter.check("key1")
            assert allowed is True


# ============================================================
# 独立 Key
# ============================================================


class TestIndependentKeys:
    async def test_different_keys_independent(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        # key1 填满
        for _ in range(5):
            await limiter.check("key1")
        allowed1, _ = await limiter.check("key1")
        assert allowed1 is False
        # key2 不受影响
        allowed2, _ = await limiter.check("key2")
        assert allowed2 is True


# ============================================================
# 优雅降级
# ============================================================


class TestGracefulDegradation:
    async def test_redis_error_allows_request(self):
        """Redis 出错时应该放行请求"""
        import fakeredis.aioredis
        bad_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        # mock pipeline 使其抛出异常
        from unittest.mock import MagicMock
        bad_redis.pipeline = MagicMock(side_effect=ConnectionError("simulated"))

        limiter = SlidingWindowRateLimiter(bad_redis)
        allowed, info = await limiter.check("key1")
        assert allowed is True
        assert info["remaining_minute"] == -1

    async def test_dummy_rate_limiter_always_allows(self):
        dummy = _DummyRateLimiter()
        for _ in range(100):
            allowed, info = await dummy.check("any_key")
            assert allowed is True
            assert info["remaining_minute"] == -1


# ============================================================
# 返回值结构
# ============================================================


class TestReturnValueStructure:
    async def test_allowed_response_keys(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        allowed, info = await limiter.check("key1")
        assert allowed is True
        assert "remaining_minute" in info
        assert "remaining_hour" in info
        assert "limit_minute" in info
        assert "limit_hour" in info

    async def test_denied_response_keys(self, fake_redis):
        limiter = SlidingWindowRateLimiter(fake_redis)
        for _ in range(5):
            await limiter.check("key1")
        allowed, info = await limiter.check("key1")
        assert allowed is False
        assert "retry_after" in info
        assert "limit" in info
        assert "current" in info
