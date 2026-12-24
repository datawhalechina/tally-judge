"""Import OpenAI Chat Completions or Responses/Agents SDK histories into a WorkflowTrace."""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, cast

from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.workflow import WorkflowStep, WorkflowTrace


class OpenAIMessagesTraceConfig(EmptyConfig):
    include_content: bool = False
    run_id: str | None = None


def _parse_json_or_text(value: Any) -> Any:
    if isinstance(value, str) and value:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _parse_arguments(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _content_text(content: Any) -> Any:
    if content is None or isinstance(content, (dict, int, float, bool)):
        return content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                return content
        return "".join(parts)
    return content


def _extract_messages(
    source: Iterable[Mapping[str, Any]] | Mapping[str, Any] | str | Path,
) -> tuple[list[Mapping[str, Any]], str | None]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return [], path.stem
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError:
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            return rows, path.stem
        if isinstance(doc, list):
            return doc, path.stem
        if isinstance(doc, Mapping):
            derived_id = (
                doc.get("run_id")
                or doc.get("id")
                or doc.get("conversation_id")
                or path.stem
            )
            items = doc.get("messages") if "messages" in doc else doc.get("output")
            if not isinstance(items, Iterable) or isinstance(
                items, (str, bytes, Mapping)
            ):
                raise ValueError(
                    "Expected an object containing a 'messages' or 'output' list"
                )
            return list(items), str(derived_id)
        raise ValueError(
            "Expected a JSON message array or object containing 'messages'"
        )
    if isinstance(source, Mapping):
        doc_map = cast(Mapping[str, Any], source)
        derived_id = (
            doc_map.get("run_id") or doc_map.get("id") or doc_map.get("conversation_id")
        )
        items = (
            doc_map.get("messages") if "messages" in doc_map else doc_map.get("output")
        )
        if not isinstance(items, Iterable) or isinstance(items, (str, bytes, Mapping)):
            raise ValueError(
                "Expected a mapping containing a 'messages' or 'output' sequence"
            )
        return (
            list(items),
            str(derived_id) if derived_id is not None else None,
        )
    return list(source), None


class OpenAIMessagesTraceImporter:
    """Convert an OpenAI-format chat message list with tool calls to a WorkflowTrace."""

    plugin = Plugin("importer", produces="trace")
    plugin_id = "importer.openai.messages_trace"
    Config = OpenAIMessagesTraceConfig

    def __init__(self, include_content: bool = False, run_id: str | None = None):
        config = OpenAIMessagesTraceConfig(
            include_content=include_content, run_id=run_id
        )
        self.include_content = config.include_content
        self.run_id = config.run_id

    def convert(
        self,
        source: Iterable[Mapping[str, Any]] | Mapping[str, Any] | str | Path,
    ) -> WorkflowTrace:
        messages, source_id = _extract_messages(source)
        tool_replies: dict[str, tuple[Literal["success", "error"], Any]] = {}
        legacy_replies: dict[str, list[tuple[Literal["success", "error"], Any]]] = {}

        for msg in messages:
            role = msg.get("role")
            item_type = msg.get("type")
            if role == "tool":
                call_id = str(msg["tool_call_id"])
                is_err = msg.get("status") == "error" or msg.get("is_error") is True
                payload = _parse_json_or_text(_content_text(msg.get("content")))
                tool_replies[call_id] = ("error" if is_err else "success", payload)
            elif item_type == "function_call_output":
                call_id = str(msg["call_id"])
                is_err = (
                    msg.get("status") in ("error", "incomplete")
                    or msg.get("is_error") is True
                )
                payload = _parse_json_or_text(_content_text(msg.get("output")))
                tool_replies[call_id] = ("error" if is_err else "success", payload)
            elif role == "function":
                fn_name = str(msg["name"])
                is_err = msg.get("status") == "error" or msg.get("is_error") is True
                payload = _parse_json_or_text(_content_text(msg.get("content")))
                legacy_replies.setdefault(fn_name, []).append(
                    ("error" if is_err else "success", payload)
                )

        steps: list[WorkflowStep] = []
        final_answer: Any = None
        turn_index = 0
        standalone_call_index = 0

        for msg in messages:
            role = msg.get("role")
            if role is None and msg.get("type") == "function_call":
                standalone_call_index += 1
                final_answer = None
                call_id = str(msg["call_id"])
                name = str(msg["name"])
                if call_id in tool_replies:
                    status, result = tool_replies[call_id]
                else:
                    status, result = "incomplete", None
                steps.append(
                    WorkflowStep(
                        step_id=f"function_call:{standalone_call_index}",
                        call_id=call_id,
                        name=name,
                        kind="tool",
                        status=status,
                        arguments=_parse_arguments(msg.get("arguments"))
                        if self.include_content
                        else None,
                        result=result if self.include_content else None,
                    )
                )
                continue
            if role != "assistant":
                continue
            turn_index += 1
            model_step_id = f"assistant:{turn_index}"
            raw_usage = msg.get("usage")
            usage: Mapping[str, Any] = (
                raw_usage if isinstance(raw_usage, Mapping) else {}
            )
            in_tokens = usage.get("prompt_tokens")
            if in_tokens is None:
                in_tokens = usage.get("input_tokens")
            out_tokens = usage.get("completion_tokens")
            if out_tokens is None:
                out_tokens = usage.get("output_tokens")

            steps.append(
                WorkflowStep(
                    step_id=model_step_id,
                    name=str(msg.get("model") or "assistant"),
                    kind="model",
                    status="success",
                    agent_id=msg.get("name")
                    if isinstance(msg.get("name"), str)
                    else None,
                    input_tokens=in_tokens if type(in_tokens) is int else None,
                    output_tokens=out_tokens if type(out_tokens) is int else None,
                )
            )

            calls = list(msg.get("tool_calls") or ())
            legacy_call = msg.get("function_call")
            if calls or isinstance(legacy_call, Mapping):
                final_answer = None
                for call_idx, call in enumerate(calls, 1):
                    fn = call["function"]
                    call_id = str(call["id"])
                    name = str(fn["name"])
                    if call_id in tool_replies:
                        status, result = tool_replies[call_id]
                    else:
                        status, result = "incomplete", None
                    steps.append(
                        WorkflowStep(
                            step_id=f"{model_step_id}:tool:{call_idx}",
                            parent_id=model_step_id,
                            call_id=call_id,
                            name=name,
                            kind="tool",
                            status=status,
                            agent_id=msg.get("name")
                            if isinstance(msg.get("name"), str)
                            else None,
                            arguments=_parse_arguments(fn.get("arguments"))
                            if self.include_content
                            else None,
                            result=result if self.include_content else None,
                        )
                    )
                if isinstance(legacy_call, Mapping) and not calls:
                    name = str(legacy_call["name"])
                    queue = legacy_replies.get(name, [])
                    if queue:
                        status, result = queue.pop(0)
                    else:
                        status, result = "incomplete", None
                    steps.append(
                        WorkflowStep(
                            step_id=f"{model_step_id}:function:1",
                            parent_id=model_step_id,
                            name=name,
                            kind="tool",
                            status=status,
                            arguments=_parse_arguments(legacy_call.get("arguments"))
                            if self.include_content
                            else None,
                            result=result if self.include_content else None,
                        )
                    )
            else:
                text_val = _content_text(msg.get("content"))
                if text_val not in (None, ""):
                    final_answer = text_val

        effective_run_id = self.run_id or source_id or "openai-messages"
        return WorkflowTrace(
            run_id=effective_run_id,
            steps=steps,
            output=final_answer if self.include_content else None,
        )
