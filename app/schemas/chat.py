import time
from typing import Optional, Literal, Union
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: Union[str, list[dict]]  # str 或多模态 content parts


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="auto", description="模型名或 'auto' 自动路由")
    messages: list[ChatMessage]
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stream: bool = Field(default=False)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)

    # 网关扩展字段（标准 OpenAI 客户端不会发送）
    cache_ttl: Optional[int] = Field(default=None, description="语义缓存 TTL(秒)")
    force_tier: Optional[int] = Field(default=None, ge=1, le=3, description="强制指定层级")


class GatewayInfo(BaseModel):
    routed_model: str
    complexity_score: int
    tier: int
    cache_hit: bool = False
    latency_ms: int = 0


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Optional[str] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage = Field(default_factory=ChatCompletionUsage)
    gateway: Optional[GatewayInfo] = None


class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChunkChoice]
    gateway: Optional[GatewayInfo] = None
