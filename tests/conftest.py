"""
测试公共 fixtures
"""
import os
import pytest
import fakeredis.aioredis

from app.config import get_settings


@pytest.fixture(autouse=True)
def reset_settings(monkeypatch):
    """每个测试前重置 lru_cache 并设置确定性测试参数"""
    monkeypatch.setenv("RATE_LIMIT_RPM", "5")
    monkeypatch.setenv("RATE_LIMIT_RPH", "10")
    monkeypatch.setenv("CB_FAILURE_THRESHOLD", "3")
    monkeypatch.setenv("CB_RECOVERY_TIMEOUT", "2")
    monkeypatch.setenv("CB_HALF_OPEN_MAX_CALLS", "2")
    monkeypatch.setenv("API_KEYS", "test-key-001,test-key-002")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def fake_redis():
    """FakeRedis 实例，替代真实 Redis"""
    return fakeredis.aioredis.FakeRedis(decode_responses=True)
