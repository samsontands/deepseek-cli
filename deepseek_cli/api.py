"""DeepSeek API client with streaming and reasoning support."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from .config import Config


class DeepSeekError(Exception):
    pass


class DeepSeekAPI:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.api_key = config.api_key
        self.base_url = config.base_url.rstrip("/")
        self.model = config.model
        self.timeout = 120
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            async with self.client.stream(
                "POST",
                "/chat/completions",
                json=payload,
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    raise DeepSeekError(
                        f"API error {response.status_code}: {body.decode('utf-8', errors='replace')}"
                    )

                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line or line == "data: [DONE]":
                        continue
                    if line.startswith("data: "):
                        data = line[6:]
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        # Handle error chunks in the stream
                        err = chunk.get("error")
                        if err and isinstance(err, dict) and err.get("message"):
                            raise DeepSeekError(f"API stream error: {err['message']}")
                        yield chunk
        except httpx.HTTPStatusError as e:
            raise DeepSeekError(f"HTTP error: {e}") from e
        except httpx.RequestError as e:
            raise DeepSeekError(f"Request failed: {e}") from e

    async def close(self) -> None:
        await self.client.aclose()

    def build_tool_result_message(
        self, tool_call_id: str, content: str
    ) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        }
