from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model_light: str = "deepseek-r1:1.5b"
    ollama_model_medium: str = "qwen3:4b"
    ollama_model_vision: str = "qwen3-vl:4b"
    embedding_model: str = "nomic-embed-text"
    ollama_request_timeout: int = 180

    # DeepSeek Cloud
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    rate_limit_rpm: int = 60
    rate_limit_rph: int = 1000

    # Semantic Cache
    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 3600
    cache_max_size: int = 10000

    # Circuit Breaker
    cb_failure_threshold: int = 5
    cb_recovery_timeout: int = 30
    cb_half_open_max_calls: int = 2

    # Gateway
    gateway_port: int = 8000
    api_keys: str = "test-key-001"

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
