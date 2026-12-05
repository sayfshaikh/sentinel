"""
Gemini: base_url https://generativelanguage.googleapis.com/v1beta/openai
Grok:   base_url https://api.x.ai/v1
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
from pydantic import BaseModel

from sentinel.generate.base import structured_runnable

if TYPE_CHECKING:
    from langchain_core.prompt_values import PromptValue
    from langchain_core.runnables import Runnable


class ChatAPIGenerator:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        context_limit: int = 4096,
        max_new_tokens: int = 1024,
        temperature: float | None = None,
        reasoning_effort: str | None = "low",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = model
        self.context_limit = context_limit
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._model = model
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._client = client or httpx.Client(timeout=timeout)

    def count_tokens(self, text: str) -> int:
        return len(text) // 4 + 1

    def structured[T: BaseModel](self, schema: type[T]) -> Runnable[PromptValue, T]:
        return structured_runnable(self._chat, schema)

    def _chat(self, messages: list[dict[str, Any]], schema: type[BaseModel]) -> str:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": self._max_new_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            },
        }
        if self._temperature is not None:
            body["temperature"] = self._temperature
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        response = self._client.post(self._url, headers=self._headers, json=body)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError(
                f"{self._model} stopped at the {self._max_new_tokens}-token cap before "
                "finishing; raise SENTINEL_GENERATOR_MAX_NEW_TOKENS (on thinking models "
                "the cap includes reasoning tokens)"
            )
        return str(choice["message"].get("content") or "")
