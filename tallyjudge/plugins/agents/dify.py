"""Run a published Dify Agent app through its streaming chat API."""

import json
import os
from importlib import import_module
from typing import Any

from pydantic import Field

from tallyjudge.plugins.agents.dify_trace import DifyTurn
from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.plugin import Plugin


class DifyAgentConfig(EmptyConfig):
    base_url: str = Field(default="https://api.dify.ai/v1", pattern=r"^https?://")
    api_key_env: str = Field(default="DIFY_API_KEY", min_length=1)
    user: str = Field(default="tallyjudge", min_length=1)
    timeout: float = Field(default=60.0, gt=0)
    include_trace: bool = False
    include_content: bool = False


class DifyAgentRunner:
    """Run one chat turn per row. Pass a conversation ID to resume a session."""

    plugin = Plugin("runner", requires=("httpx",), extra="dify")
    Config = DifyAgentConfig
    plugin_id = "runner.dify.agent"

    def __init__(self, **settings: Any):
        self.config = DifyAgentConfig(**settings)
        self._client = import_module("httpx").AsyncClient
        self._key = os.environ[self.config.api_key_env]

    async def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        """Return the final answer, Dify conversation ID and optional tool trace."""
        payload = {
            "query": row["user_input"],
            "inputs": row.get("inputs", {}),
            "user": self.config.user,
            "response_mode": "streaming",
        }
        if row.get("conversation_id"):
            payload["conversation_id"] = row["conversation_id"]
        turn = DifyTurn(include_content=self.config.include_content)
        url = f"{self.config.base_url.rstrip('/')}/chat-messages"
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Accept": "text/event-stream",
        }
        async with self._client(timeout=self.config.timeout) as client:
            async with client.stream(
                "POST", url, json=payload, headers=headers
            ) as reply:
                reply.raise_for_status()
                async for line in reply.aiter_lines():
                    # Dify sends one JSON object per data line and bare event: ping frames.
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    if event["event"] == "error":
                        raise RuntimeError(
                            f"Dify chat failed: {event.get('code', 'error')}"
                        )
                    if (
                        event["event"] == "agent_thought"
                        and not self.config.include_trace
                    ):
                        continue
                    turn.add(event)
                    if event["event"] == "message_end":
                        break
                else:
                    raise ValueError("Dify stream ended before message_end")
        answer, trace = turn.finish()
        if answer is None:
            raise ValueError("Dify completed the turn without an answer")
        output = {
            "response": answer,
            "conversation_id": trace.attributes["dify.conversation_id"],
        }
        if self.config.include_trace:
            output["trace"] = trace.model_dump(mode="json")
        return output
