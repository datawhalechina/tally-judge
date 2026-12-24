"""Run a RAGFlow chat assistant and extract grounded citations and chunk IDs."""

import os
from collections.abc import Iterable, Mapping
from importlib import import_module
from typing import Any

from pydantic import Field

from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.plugin import Plugin


class RagflowChatConfig(EmptyConfig):
    base_url: str = Field(pattern=r"^https?://")
    chat_id: str = Field(min_length=1)
    api_key_env: str = Field(default="RAGFLOW_API_KEY", min_length=1)
    timeout: float = Field(default=60.0, gt=0)


def _api_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    for suffix in ("/api/v1", "/v1", "/api"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def _extract_chunks(reference: Any) -> Iterable[Any]:
    if isinstance(reference, list):
        return reference
    if isinstance(reference, Mapping):
        chunks = reference.get("chunks")
        if isinstance(chunks, list):
            return chunks
        if isinstance(chunks, Mapping):
            return chunks.values()
    return ()


class RagflowChatRunner:
    """Query a RAGFlow chat assistant via /api/v1/chats/{chat_id}/completions."""

    plugin = Plugin("runner", requires=("httpx",), extra="ragflow")
    Config = RagflowChatConfig
    plugin_id = "runner.ragflow.chat"

    def __init__(self, **settings: Any):
        self.config = RagflowChatConfig(**settings)
        self._client = import_module("httpx").AsyncClient
        self._key = os.environ[self.config.api_key_env]

    async def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        root = _api_root(self.config.base_url)
        headers = {"Authorization": f"Bearer {self._key}"}
        session_id = row.get("session_id")

        async with self._client(timeout=self.config.timeout) as client:
            if not session_id:
                # RAGFlow's /completions discards `question` and returns only the
                # assistant greeting when `session_id` is omitted.
                session_reply = await client.post(
                    f"{root}/api/v1/chats/{self.config.chat_id}/sessions",
                    json={"name": "tallyjudge"},
                    headers=headers,
                )
                session_reply.raise_for_status()
                session_body = session_reply.json()
                if session_body.get("code") != 0:
                    raise RuntimeError(
                        f"RAGFlow session creation failed (code={session_body.get('code')}): "
                        f"{session_body.get('message', 'error')}"
                    )
                session_data = session_body.get("data")
                if not isinstance(session_data, Mapping) or not session_data.get("id"):
                    raise ValueError("RAGFlow session creation did not return data.id")
                session_id = str(session_data["id"])

            reply = await client.post(
                f"{root}/api/v1/chats/{self.config.chat_id}/completions",
                json={
                    "question": row["user_input"],
                    "stream": False,
                    "session_id": str(session_id),
                },
                headers=headers,
            )
            reply.raise_for_status()
            body = reply.json()

        code = body.get("code")
        if code != 0:
            raise RuntimeError(
                f"RAGFlow chat failed (code={code}): {body.get('message', 'error')}"
            )
        data = body.get("data")
        if not isinstance(data, Mapping) or not isinstance(data.get("answer"), str):
            raise ValueError("RAGFlow response did not contain a valid answer string")

        contexts: list[str] = []
        context_ids: list[str] = []
        for chunk in _extract_chunks(data.get("reference")):
            if not isinstance(chunk, Mapping):
                continue
            text = chunk.get("content")
            if not isinstance(text, str):
                text = chunk.get("content_with_weight")
            if isinstance(text, str) and text:
                contexts.append(text)
            cid = chunk.get("chunk_id")
            if cid is None:
                cid = chunk.get("id")
            if cid is not None:
                context_ids.append(str(cid))

        return {
            "response": data["answer"],
            "retrieved_contexts": contexts,
            "retrieved_context_ids": context_ids,
            "session_id": str(data.get("session_id") or session_id),
        }
