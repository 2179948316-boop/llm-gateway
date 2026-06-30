"""
DeepSeek 云端 API 适配器 — OpenAI 兼容格式

通过 httpx 调用 https://api.deepseek.com/v1/chat/completions，
流式和非流式均使用 OpenAI SSE 格式。
"""

import json
import logging
from typing import AsyncGenerator, Optional

import httpx

from app.config import get_settings
from app.providers.base import ProviderError

logger = logging.getLogger("gateway.deepseek_cloud")


class DeepSeekCloudProvider:
    """DeepSeek 云端 API 适配器"""

    def __init__(self):
        self._settings = get_settings()
        self._base_url = self._settings.deepseek_base_url
        self._api_key = self._settings.deepseek_api_key
        self._timeout = 120

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self, model: str, messages: list[dict], stream: bool, options: Optional[dict] = None
    ) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if options:
            if "temperature" in options:
                payload["temperature"] = options["temperature"]
            if "top_p" in options:
                payload["top_p"] = options["top_p"]
            if "num_predict" in options:
                payload["max_tokens"] = options["num_predict"]  # Ollama→OpenAI 映射
        return payload

    async def chat_stream(
        self, model: str, messages: list[dict], options: Optional[dict] = None
    ) -> AsyncGenerator[str, None]:
        url = f"{self._base_url}/v1/chat/completions"
        payload = self._build_payload(model, messages, stream=True, options=options)

        async with httpx.AsyncClient(timeout=httpx.Timeout(self._timeout, connect=10)) as client:
            try:
                async with client.stream(
                    "POST", url, json=payload, headers=self._headers()
                ) as response:
                    if response.status_code != 200:
                        body = await response.aread()
                        raise ProviderError(
                            f"DeepSeek Cloud returned {response.status_code}: "
                            f"{body.decode(errors='replace')}"
                        )

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break

                        try:
                            data = json.loads(data_str)
                            choices = data.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    yield content
                        except json.JSONDecodeError:
                            continue

            except httpx.TimeoutException:
                raise ProviderError(f"DeepSeek Cloud timeout for model {model}")
            except httpx.ConnectError:
                raise ProviderError(f"Cannot connect to DeepSeek Cloud at {self._base_url}")
            except ProviderError:
                raise
            except Exception as e:
                raise ProviderError(f"DeepSeek Cloud stream error: {e}")

    async def chat_complete(
        self, model: str, messages: list[dict], options: Optional[dict] = None
    ) -> str:
        url = f"{self._base_url}/v1/chat/completions"
        payload = self._build_payload(model, messages, stream=False, options=options)

        async with httpx.AsyncClient(timeout=httpx.Timeout(self._timeout, connect=10)) as client:
            try:
                response = await client.post(url, json=payload, headers=self._headers())
                if response.status_code != 200:
                    raise ProviderError(
                        f"DeepSeek Cloud returned {response.status_code}: {response.text}"
                    )
                data = response.json()
                choices = data.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "")
                return ""
            except httpx.TimeoutException:
                raise ProviderError(f"DeepSeek Cloud timeout for model {model}")
            except httpx.ConnectError:
                raise ProviderError(f"Cannot connect to DeepSeek Cloud")
            except ProviderError:
                raise
            except Exception as e:
                raise ProviderError(f"DeepSeek Cloud request error: {e}")

    async def is_available(self) -> bool:
        """检查 API Key 是否配置"""
        return bool(self._api_key) and self._api_key != "your-api-key-here"


# 全局单例
deepseek_provider = DeepSeekCloudProvider()
