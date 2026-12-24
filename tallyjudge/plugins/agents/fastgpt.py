"""Run a FastGPT application via its detail-enabled chat completions API."""

import os
from collections.abc import Mapping
from importlib import import_module
from typing import Any

from pydantic import Field

from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.plugin import Plugin


class FastgptChatConfig(EmptyConfig):
    base_url: str = Field(default="https://api.fastgpt.in", pattern=r"^https?://")
    api_key_env: str = Field(default="FASTGPT_API_KEY", min_length=1)
    app_id: str | None = Field(default=None, min_length=1)
    timeout: float = Field(default=60.0, gt=0)


def _endpoint_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith(("/api/v1", "/v1")):
        return f"{base}/chat/completions"
    if base.endswith("/api"):
        return f"{base}/v1/chat/completions"
    return f"{base}/api/v1/chat/completions"


def _quote_text(quote: Mapping[str, Any]) -> str | None:
    q = str(quote.get("q") or "").strip()
    a = str(quote.get("a") or "").strip()
    if q and a and q != a:
        return f"{q}\n{a}"
    return (a or q) or None


class FastgptChatRunner:
    """Query a FastGPT app with detail=True and extract answer, quotes, and chunk IDs."""

    plugin = Plugin("runner", requires=("httpx",), extra="fastgpt")
    Config = FastgptChatConfig
    plugin_id = "runner.fastgpt.chat"

    def __init__(self, **settings: Any):
        self.config = FastgptChatConfig(**settings)
        self._client = import_module("httpx").AsyncClient
        self._key = os.environ[self.config.api_key_env]

    async def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        messages = (
            row["messages"]
            if isinstance(row.get("messages"), list)
            else [{"role": "user", "content": row["user_input"]}]
        )
        payload: dict[str, Any] = {
            "messages": messages,
            "stream": False,
            "detail": True,
        }
        if self.config.app_id is not None:
            payload["appId"] = self.config.app_id
        if row.get("chat_id"):
            payload["chatId"] = row["chat_id"]
        if isinstance(row.get("variables"), Mapping):
            payload["variables"] = dict(row["variables"])

        url = _endpoint_url(self.config.base_url)
        headers = {"Authorization": f"Bearer {self._key}"}

        async with self._client(timeout=self.config.timeout) as client:
            reply = await client.post(url, json=payload, headers=headers)
            reply.raise_for_status()
            body = reply.json()

        choices = body.get("choices")
        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], Mapping)
            or not isinstance(choices[0].get("message"), Mapping)
            or not isinstance(choices[0]["message"].get("content"), str)
        ):
            raise ValueError(
                "FastGPT response did not contain choices[0].message.content"
            )

        contexts: list[str] = []
        context_ids: list[str] = []
        seen_keys: set[tuple[str | None, str | None]] = set()
        response_data = body.get("responseData")
        if isinstance(response_data, list):
            for node in response_data:
                if not isinstance(node, Mapping):
                    continue
                quotes = node.get("quoteList")
                if not isinstance(quotes, list):
                    continue
                for quote in quotes:
                    if not isinstance(quote, Mapping):
                        continue
                    raw_id = quote.get("id")
                    if raw_id is None:
                        raw_id = quote.get("dataId") or quote.get("_id")
                    qid = str(raw_id) if raw_id is not None else None
                    text = _quote_text(quote)
                    dedup_key = (qid, text)
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    if text is not None:
                        contexts.append(text)
                    if qid is not None:
                        context_ids.append(qid)

        output: dict[str, Any] = {
            "response": choices[0]["message"]["content"],
            "retrieved_contexts": contexts,
            "retrieved_context_ids": context_ids,
        }
        if body.get("id"):
            output["response_id"] = str(body["id"])
        return output
