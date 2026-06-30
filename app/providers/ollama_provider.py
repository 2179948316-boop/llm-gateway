import json
import logging
from typing import AsyncGenerator, Optional

import httpx

from app.config import get_settings
from app.providers.base import ProviderError

logger = logging.getLogger("gateway.ollama")


class OllamaProvider:
    """Ollama 本地模型适配器 — httpx + /api/chat NDJSON 流式"""

    def __init__(self):
        self._settings = get_settings()
        self._base_url = self._settings.ollama_base_url
        self._timeout = self._settings.ollama_request_timeout

    def _build_payload(
        self, model: str, messages: list[dict], stream: bool, options: Optional[dict] = None
    ) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if options:
            payload["options"] = options
        return payload

    async def chat_stream(
        self, model: str, messages: list[dict], options: Optional[dict] = None
    ) -> AsyncGenerator[str, None]:
        url = f"{self._base_url}/api/chat"
        payload = self._build_payload(model, messages, stream=True, options=options)

        async with httpx.AsyncClient(timeout=httpx.Timeout(self._timeout, connect=10)) as client:
            try:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code != 200:
                        body = await response.aread()
                        raise ProviderError(
                            f"Ollama returned {response.status_code}: {body.decode(errors='replace')}"
                        )

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content

                        if data.get("done", False):
                            break

            except httpx.TimeoutException:
                raise ProviderError(f"Ollama timeout after {self._timeout}s for model {model}")
            except httpx.ConnectError:
                raise ProviderError(f"Cannot connect to Ollama at {self._base_url}")
            except ProviderError:
                raise
            except Exception as e:
                raise ProviderError(f"Ollama stream error: {e}")

    async def chat_complete(
        self, model: str, messages: list[dict], options: Optional[dict] = None
    ) -> str:
        url = f"{self._base_url}/api/chat"
        payload = self._build_payload(model, messages, stream=False, options=options)

        async with httpx.AsyncClient(timeout=httpx.Timeout(self._timeout, connect=10)) as client:
            try:
                response = await client.post(url, json=payload)
                if response.status_code != 200:
                    raise ProviderError(
                        f"Ollama returned {response.status_code}: {response.text}"
                    )
                data = response.json()
                return data.get("message", {}).get("content", "")
            except httpx.TimeoutException:
                raise ProviderError(f"Ollama timeout after {self._timeout}s for model {model}")
            except httpx.ConnectError:
                raise ProviderError(f"Cannot connect to Ollama at {self._base_url}")
            except ProviderError:
                raise
            except Exception as e:
                raise ProviderError(f"Ollama request error: {e}")

    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self._base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[dict]:
        """列出 Ollama 本地已下载的模型"""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(f"{self._base_url}/api/tags")
                if resp.status_code == 200:
                    data = resp.json()
                    return [
                        {"name": m["name"], "size": m.get("size", 0)}
                        for m in data.get("models", [])
                    ]
        except Exception:
            pass
        return []


# 全局单例
ollama_provider = OllamaProvider()
