from typing import Protocol, AsyncGenerator, Optional


class ModelProvider(Protocol):
    """模型提供者协议 — Ollama / DeepSeek Cloud 等都实现此接口"""

    async def chat_stream(
        self, model: str, messages: list[dict], options: Optional[dict] = None
    ) -> AsyncGenerator[str, None]:
        """流式返回内容文本块"""
        ...

    async def chat_complete(
        self, model: str, messages: list[dict], options: Optional[dict] = None
    ) -> str:
        """返回完整响应文本"""
        ...

    async def is_available(self) -> bool:
        """健康检查"""
        ...


class ProviderError(Exception):
    """Provider 调用失败"""
    pass


class CircuitBreakerOpenError(Exception):
    """熔断器打开，该模型不可用"""
    def __init__(self, model: str):
        self.model = model
        super().__init__(f"Circuit breaker is OPEN for model: {model}")
