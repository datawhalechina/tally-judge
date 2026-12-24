"""Run a published Dify Workflow or Chatflow app through its streaming API."""

import json
import os
from collections.abc import Mapping
from importlib import import_module
from typing import Any, Literal

from pydantic import Field

from tallyjudge.plugins.agents.dify_workflow_trace import DifyWorkflowRun
from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.plugin import Plugin


class DifyWorkflowConfig(EmptyConfig):
    base_url: str = Field(default="https://api.dify.ai/v1", pattern=r"^https?://")
    api_key_env: str = Field(default="DIFY_API_KEY", min_length=1)
    app_mode: Literal["workflow", "chatflow"] = "workflow"
    user: str = Field(default="tallyjudge", min_length=1)
    input_field: str = Field(default="query", min_length=1)
    output_key: str | None = Field(default=None, min_length=1)
    timeout: float = Field(default=60.0, gt=0)
    include_trace: bool = False
    include_content: bool = False


def _select_response(
    outputs: dict[str, Any] | None,
    output_key: str | None,
    streamed_text: str | None,
    *,
    prefer_stream: bool = False,
) -> str:
    if output_key is not None:
        if not outputs or output_key not in outputs:
            raise ValueError(
                f"Configured output_key {output_key!r} not found in workflow outputs"
            )
        selected = outputs[output_key]
    elif prefer_stream and streamed_text is not None:
        return streamed_text
    elif outputs:
        selected = next(iter(outputs.values())) if len(outputs) == 1 else outputs
    elif streamed_text is not None:
        return streamed_text
    else:
        raise ValueError("Dify workflow completed without outputs")
    if isinstance(selected, str):
        return selected
    return json.dumps(selected, ensure_ascii=False)


class DifyWorkflowRunner:
    """Execute one Dify Workflow (/workflows/run) or Chatflow (/chat-messages) turn per sample."""

    plugin = Plugin("runner", requires=("httpx",), extra="dify")
    Config = DifyWorkflowConfig
    plugin_id = "runner.dify.workflow"

    def __init__(self, **settings: Any):
        self.config = DifyWorkflowConfig(**settings)
        self._client = import_module("httpx").AsyncClient
        self._key = os.environ[self.config.api_key_env]

    async def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        raw_inputs = row.get("inputs")
        inputs = dict(raw_inputs) if isinstance(raw_inputs, Mapping) else {}
        is_chatflow = self.config.app_mode == "chatflow"
        if is_chatflow:
            payload: dict[str, Any] = {
                "query": row["user_input"],
                "inputs": inputs,
                "user": self.config.user,
                "response_mode": "streaming",
            }
            if row.get("conversation_id"):
                payload["conversation_id"] = row["conversation_id"]
            endpoint = "chat-messages"
            terminal_event = "message_end"
        else:
            if "user_input" in row and self.config.input_field not in inputs:
                inputs[self.config.input_field] = row["user_input"]
            payload = {
                "inputs": inputs,
                "user": self.config.user,
                "response_mode": "streaming",
            }
            endpoint = "workflows/run"
            terminal_event = "workflow_finished"

        run = DifyWorkflowRun(include_content=self.config.include_content)
        url = f"{self.config.base_url.rstrip('/')}/{endpoint}"
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Accept": "text/event-stream",
        }
        saw_workflow_finished = False
        async with self._client(timeout=self.config.timeout) as client:
            async with client.stream(
                "POST", url, json=payload, headers=headers
            ) as reply:
                reply.raise_for_status()
                async for line in reply.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    if event["event"] == "error":
                        detail = event.get("message") or event.get("code") or "error"
                        raise RuntimeError(f"Dify workflow failed: {detail}")
                    run.add(event)
                    if event["event"] == "workflow_finished":
                        saw_workflow_finished = True
                    if event["event"] == terminal_event:
                        break
                else:
                    if not (is_chatflow and saw_workflow_finished):
                        raise ValueError(
                            f"Dify workflow stream ended before {terminal_event}"
                        )

        trace = run.finish()
        if trace.steps[0].status != "success":
            detail = run.workflow_error or trace.steps[0].status
            raise RuntimeError(f"Dify workflow run did not succeed: {detail}")

        response_text = _select_response(
            run.outputs,
            self.config.output_key,
            run.streamed_text,
            prefer_stream=is_chatflow,
        )
        output: dict[str, Any] = {
            "response": response_text,
            "workflow_run_id": trace.run_id,
            "outputs": run.outputs or {},
        }
        if run.conversation_id is not None:
            output["conversation_id"] = run.conversation_id
        if run.retrieved_contexts:
            output["retrieved_contexts"] = run.retrieved_contexts
        if run.retrieved_context_ids:
            output["retrieved_context_ids"] = run.retrieved_context_ids
        if self.config.include_trace:
            output["trace"] = trace.model_dump(mode="json")
        return output
