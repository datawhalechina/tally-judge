import heapq
import json
from collections import defaultdict
from collections.abc import Collection
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.workflow import WorkflowStep, WorkflowTrace

_KINDS: dict[str, Literal["workflow", "tool", "model"]] = {
    "TOOL": "tool",
    "LLM": "model",
}
_ERROR = (2, "STATUS_CODE_ERROR")


def _attributes(span: dict[str, Any]) -> dict[str, Any]:
    values = {}
    for item in span.get("attributes", ()):
        value = item["value"]
        if "intValue" in value:
            values[item["key"]] = int(value["intValue"])
        else:
            for name in ("stringValue", "doubleValue", "boolValue"):
                if name in value:
                    values[item["key"]] = value[name]
    return values


def _tool_arguments(attributes: dict[str, Any]) -> dict[str, Any] | None:
    payload = attributes.get("input.value")
    mime = attributes.get("input.mime_type", "").partition(";")[0].strip().lower()
    if payload is None or mime not in ("", "application/json"):
        return None
    try:
        value = json.loads(payload)
    except json.JSONDecodeError:
        if mime:
            raise
        return None
    return value if isinstance(value, dict) else None


def _ordered_spans(
    spans: list[dict[str, Any]], known: set[str]
) -> list[dict[str, Any]]:
    """Visit parents first, choosing the earliest available span at each step."""
    children: dict[str, list[tuple[int, int]]] = defaultdict(list)
    ready: list[tuple[int, int]] = []
    for index, span in enumerate(spans):
        priority = (int(span["startTimeUnixNano"]), index)
        parent = span.get("parentSpanId")
        if parent in known:
            children[parent].append(priority)
        else:
            ready.append(priority)
    heapq.heapify(ready)
    ordered = []
    while ready:
        _, index = heapq.heappop(ready)
        span = spans[index]
        ordered.append(span)
        for child in children.get(span["spanId"], ()):
            heapq.heappush(ready, child)
    if len(ordered) != len(spans):
        raise ValueError("Span parent links must be acyclic")
    return ordered


class OpenInferenceTraceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    include_content: bool = False
    run_id: str | None = None


class OpenInferenceTrace:
    plugin = Plugin("importer", produces="trace")
    plugin_id = "importer.otlp.openinference"
    Config = OpenInferenceTraceConfig

    def __init__(self, include_content: bool = False, run_id: str | None = None):
        config = OpenInferenceTraceConfig(
            include_content=include_content, run_id=run_id
        )
        self.include_content = config.include_content
        self.run_id = config.run_id

    def _step(self, span: dict[str, Any], known: Collection[str]) -> WorkflowStep:
        attributes = _attributes(span)
        kind = attributes.get("openinference.span.kind", "UNKNOWN")
        parent = span.get("parentSpanId")
        return WorkflowStep(
            step_id=span["spanId"],
            parent_id=parent if parent in known else None,
            name=attributes.get("tool.name", span["name"]),
            kind=_KINDS.get(kind, "workflow"),
            status="error"
            if span.get("status", {}).get("code") in _ERROR
            else "success",
            arguments=_tool_arguments(attributes)
            if self.include_content and kind == "TOOL"
            else None,
            result=attributes.get("output.value") if self.include_content else None,
            agent_id=attributes.get("agent.name"),
            started_at=int(span["startTimeUnixNano"]) / 1e9,
            ended_at=int(span["endTimeUnixNano"]) / 1e9,
            input_tokens=attributes.get("llm.token_count.prompt"),
            output_tokens=attributes.get("llm.token_count.completion"),
            attributes={
                key: attributes[key]
                for key in ("openinference.span.kind", "graph.node.id")
                if key in attributes
            },
        )

    def convert(self, source: dict[str, Any]) -> WorkflowTrace:
        spans = [
            span
            for resource in source["resourceSpans"]
            for scope in resource["scopeSpans"]
            for span in scope["spans"]
        ]
        traces = {span["traceId"] for span in spans}
        if len(traces) != 1:
            raise ValueError("The export must contain the spans of exactly one trace")
        known = {span["spanId"] for span in spans}
        if len(known) != len(spans):
            raise ValueError("Span IDs must be unique")
        spans = _ordered_spans(spans, known)
        return WorkflowTrace(
            run_id=self.run_id or traces.pop(),
            steps=[self._step(span, known) for span in spans],
            output=_attributes(spans[0]).get("output.value")
            if self.include_content
            else None,
        )
