"""Import a Deep Agents run from LangChain v2 runnable events."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from tallyjudge.plugins.adapters.workflow import LangChainTrace
from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.workflow import WorkflowStep, WorkflowTrace


def _command_reply(update: Any, call_id: str | None) -> Any:
    """Select the tool reply from a state update without retaining private state."""
    if not isinstance(update, Mapping):
        return None
    replies = []
    for message in update.get("messages", []):
        if isinstance(message, Mapping):
            kind, reply_id = message.get("type"), message.get("tool_call_id")
        else:
            kind = getattr(message, "type", None)
            reply_id = getattr(message, "tool_call_id", None)
        if kind == "tool" and reply_id and (call_id is None or call_id == reply_id):
            replies.append(message)
    return replies[0] if len(replies) == 1 else None


def _final_answer(state: Mapping[str, Any]) -> Any:
    messages = state.get("messages")
    if not messages:
        return None
    last = messages[-1]
    if isinstance(last, Mapping):
        return (
            last.get("content")
            if last.get("type") == "ai" and not last.get("tool_calls")
            else None
        )
    return last.content if last.type == "ai" and not last.tool_calls else None


class DeepAgentsTraceImporter(LangChainTrace):
    """Convert one Deep Agents astream_events(version="v2") stream to a trace."""

    plugin = Plugin("importer", produces="trace")
    plugin_id = "importer.deepagents.trace"

    def convert(self, source: Iterable[Mapping[str, Any]]) -> WorkflowTrace:
        """Preserve agent names and delegation links on the steps actually observed."""
        identities: dict[str, tuple[str | None, str | None]] = {}
        answer = None

        def events() -> Iterator[Mapping[str, Any]]:
            nonlocal answer
            for event in source:
                label = event["event"]
                if label.endswith("_start"):
                    meta = event.get("metadata", {})
                    identities[str(event["run_id"])] = (
                        meta.get("lc_agent_name"),
                        meta.get("lc_subagent_tool_call_id"),
                    )
                elif (
                    self.include_content
                    and label == "on_chain_end"
                    and not event["parent_ids"]
                ):
                    state = event["data"].get("output")
                    if isinstance(state, Mapping):
                        answer = _final_answer(state)
                yield event

        trace = super().convert(events())
        if not trace.steps:
            raise ValueError("Expected Deep Agents v2 runnable events from one run")
        for step in trace.steps:
            step.agent_id, delegate_call = identities[step.step_id]
            if delegate_call is not None:
                step.attributes["deepagents.delegation_call_id"] = delegate_call
        trace.output = answer
        return trace

    def _record_tool_result(self, step: WorkflowStep, output: Any) -> None:
        # Live LangGraph Commands carry private state; the built-in task tool
        # also yields this shape as a plain mapping in serialized v2 events.
        if isinstance(output, Mapping):
            if step.name == "task" and "update" in output:
                output = _command_reply(output["update"], step.call_id)
        elif hasattr(output, "update"):
            output = _command_reply(output.update, step.call_id)
        super()._record_tool_result(step, output)
