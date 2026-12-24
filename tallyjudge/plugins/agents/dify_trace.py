"""Import one Dify Agent chat stream, including native tool activity when recorded."""

import json
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.workflow import WorkflowStep, WorkflowTrace


class DifyTraceConfig(EmptyConfig):
    include_content: bool = False


_TOOL_STATUS: dict[
    str, Literal["success", "error", "cancelled", "skipped", "incomplete"]
] = {
    "succeeded": "success",
    "failed": "error",
    "cancelled": "cancelled",
    "not_executed": "skipped",
    "started": "incomplete",
    "running": "incomplete",
}


def _json_value(value: Any) -> Any:
    if isinstance(value, str) and value:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            # Observations may be plain text and an interrupted input may be partial JSON.
            return value
    return value


def _tool_steps(thought_id: str, snapshot: dict[str, Any]) -> Iterable[WorkflowStep]:
    activity = snapshot.get("tool_activity")
    names = [activity["tool_name"]] if activity else snapshot["tool"].split(";")
    arguments = _json_value(snapshot.get("tool_input"))
    observation = _json_value(snapshot.get("observation"))
    for index, name in enumerate(names):
        args, result = arguments, observation
        if not activity:
            # Legacy function calls share name-keyed arguments and observations.
            if names.count(name) > 1:
                args = result = None
            else:
                if isinstance(args, dict) and name in args:
                    args = args[name]
                elif len(names) > 1:
                    args = None
                if isinstance(result, dict) and name in result:
                    result = result[name]
                elif len(names) > 1:
                    result = None
        yield WorkflowStep(
            step_id=f"thought:{thought_id}:{index}",
            parent_id="turn",
            kind="tool",
            name=name,
            call_id=activity["tool_call_id"] if activity else None,
            status=_TOOL_STATUS[activity["status"]] if activity else "incomplete",
            arguments=args if isinstance(args, dict) else None,
            result=None if result == "" else result,
        )


class DifyTurn:
    """Accumulate one chat turn from either a live stream or a saved event sequence."""

    def __init__(self, *, include_content: bool):
        self.include_content = include_content
        self._ids: dict[str, str] = {}
        self._answer: list[str] = []
        self._thoughts: dict[str, dict[str, Any]] = {}
        self._root = WorkflowStep(
            step_id="turn", name="dify.agent", kind="workflow", status="incomplete"
        )

    def add(self, event: Mapping[str, Any]) -> None:
        """Consume a decoded SSE data frame, retaining only fields used by evaluation."""
        kind = event["event"]
        if "workflow_run_id" in event:
            raise ValueError("Expected Dify Agent events, received a workflow run")
        for field in ("task_id", "message_id", "conversation_id"):
            value = event.get(field)
            if value and self._ids.setdefault(field, value) != value:
                raise ValueError(f"Dify events belong to different turns ({field})")

        if kind == "agent_message":
            self._answer.append(event["answer"])
        elif kind in ("message", "message_replace"):
            self._answer = [event["answer"]]
        elif kind == "agent_thought":
            thought_id = event["id"]
            if not (
                event.get("tool")
                or event.get("tool_activity")
                or thought_id in self._thoughts
            ):
                return
            # Updates carry the latest snapshot of the same thought. Never copy reasoning text.
            snapshot = self._thoughts.setdefault(thought_id, {})
            if event.get("tool"):
                snapshot["tool"] = event["tool"]
            if activity := event.get("tool_activity"):
                snapshot["tool_activity"] = {
                    key: activity[key]
                    for key in ("tool_name", "tool_call_id", "status")
                }
            if self.include_content:
                for key in ("tool_input", "observation"):
                    if key in event:
                        snapshot[key] = event[key]
        elif kind == "message_end":
            self._root.status = "success"
            usage = event.get("metadata", {}).get("usage", {})
            self._root.input_tokens = usage.get("prompt_tokens")
            self._root.output_tokens = usage.get("completion_tokens")
        elif kind == "error":
            self._root.status = "error"
            if event.get("code"):
                self._root.attributes["dify.error_code"] = event["code"]

    def finish(self) -> tuple[str | None, WorkflowTrace]:
        """Return the assembled reply separately from the optionally redacted trace."""
        run_id = self._ids.get("task_id") or self._ids.get("message_id")
        if not run_id:
            raise ValueError("A Dify chat turn requires a task_id or message_id")
        answer = "".join(self._answer) if self._answer else None
        steps = [self._root]
        for thought_id, snapshot in self._thoughts.items():
            steps.extend(_tool_steps(thought_id, snapshot))
        return answer, WorkflowTrace(
            run_id=run_id,
            steps=steps,
            output=answer if self.include_content else None,
            attributes={f"dify.{key}": value for key, value in self._ids.items()},
        )


class DifyTraceImporter:
    """Convert the decoded events of one Dify Agent chat turn to a workflow trace."""

    plugin = Plugin("importer", produces="trace")
    plugin_id = "importer.dify.trace"
    Config = DifyTraceConfig

    def __init__(self, include_content: bool = False):
        self.include_content = DifyTraceConfig(
            include_content=include_content
        ).include_content

    def convert(self, source: Iterable[Mapping[str, Any]]) -> WorkflowTrace:
        """Keep native tool outcomes and mark calls without execution evidence incomplete."""
        turn = DifyTurn(include_content=self.include_content)
        for event in source:
            turn.add(event)
        _, trace = turn.finish()
        return trace
