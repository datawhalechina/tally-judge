"""Import one Dify Workflow or Chatflow node stream into a WorkflowTrace."""

from collections.abc import Iterable, Mapping
from typing import Any, Literal

from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.workflow import WorkflowStep, WorkflowTrace


class DifyWorkflowTraceConfig(EmptyConfig):
    include_content: bool = False


_NODE_KINDS: dict[str, Literal["workflow", "tool", "model"]] = {
    "tool": "tool",
    "http-request": "tool",
    "llm": "model",
    "question-classifier": "model",
    "parameter-extractor": "model",
}
_NODE_STATUS: dict[
    str, Literal["success", "error", "cancelled", "skipped", "incomplete"]
] = {
    "succeeded": "success",
    "failed": "error",
    "exception": "error",
    "stopped": "cancelled",
    "running": "incomplete",
}


def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _node_tokens(metadata: Mapping[str, Any]) -> tuple[int | None, int | None]:
    usage = metadata.get("usage")
    source = usage if isinstance(usage, Mapping) else metadata
    prompt = source.get("prompt_tokens")
    completion = source.get("completion_tokens")
    return (
        prompt if type(prompt) is int and prompt >= 0 else None,
        completion if type(completion) is int and completion >= 0 else None,
    )


class DifyWorkflowRun:
    """Accumulate one Dify workflow or chatflow execution from SSE data frames."""

    def __init__(self, *, include_content: bool):
        self.include_content = include_content
        self._ids: dict[str, str] = {}
        self._steps: dict[str, WorkflowStep] = {}
        self._text_chunks: list[str] = []
        self._outputs: dict[str, Any] | None = None
        self._workflow_error: str | None = None
        self._retrieved_contexts: list[str] = []
        self._retrieved_context_ids: list[str] = []
        self._seen_chunks: set[tuple[str | None, str | None]] = set()
        self._saw_workflow_event = False
        self._root = WorkflowStep(
            step_id="workflow",
            name="dify.workflow",
            kind="workflow",
            status="incomplete",
        )

    @property
    def outputs(self) -> dict[str, Any] | None:
        return self._outputs

    @property
    def workflow_error(self) -> str | None:
        return self._workflow_error

    @property
    def retrieved_contexts(self) -> list[str]:
        return list(self._retrieved_contexts)

    @property
    def retrieved_context_ids(self) -> list[str]:
        return list(self._retrieved_context_ids)

    @property
    def streamed_text(self) -> str | None:
        return "".join(self._text_chunks) if self._text_chunks else None

    @property
    def conversation_id(self) -> str | None:
        return self._ids.get("conversation_id")

    def _collect_chunks(self, items: Any) -> None:
        if not isinstance(items, list):
            return
        for chunk in items:
            if not isinstance(chunk, Mapping):
                continue
            raw_content = chunk.get("content")
            content = (
                raw_content if isinstance(raw_content, str) and raw_content else None
            )
            meta = chunk.get("metadata")
            meta_map = meta if isinstance(meta, Mapping) else {}
            raw_id = (
                chunk.get("segment_id")
                or chunk.get("id")
                or meta_map.get("segment_id")
                or meta_map.get("_node_id")
                or chunk.get("document_id")
                or meta_map.get("document_id")
                or meta_map.get("doc_id")
            )
            cid = str(raw_id) if raw_id is not None else None
            if content is None and cid is None:
                continue
            key = (cid, content)
            if key in self._seen_chunks:
                continue
            self._seen_chunks.add(key)
            if content is not None:
                self._retrieved_contexts.append(content)
            if cid is not None:
                self._retrieved_context_ids.append(cid)

    def _upsert_node(self, data: Mapping[str, Any], *, terminal: bool) -> None:
        step_key = f"node:{data.get('id') or data['node_id']}"
        node_type = str(data.get("node_type") or "workflow")
        kind = _NODE_KINDS.get(node_type, "workflow")
        title = str(data.get("title") or data["node_id"])
        step = self._steps.get(step_key)
        if step is None:
            step = WorkflowStep(
                step_id=step_key,
                parent_id="workflow",
                name=title,
                kind=kind,
                status="incomplete",
                started_at=_as_float(data.get("created_at")),
                attributes={
                    "dify.node_id": str(data["node_id"]),
                    "dify.node_type": node_type,
                },
            )
            self._steps[step_key] = step

        inputs = data.get("inputs")
        if self.include_content and kind == "tool" and isinstance(inputs, Mapping):
            step.arguments = dict(inputs)

        if not terminal:
            return

        raw_status = str(data.get("status") or "")
        step.status = _NODE_STATUS.get(raw_status, "incomplete")
        elapsed = _as_float(data.get("elapsed_time"))
        if step.started_at is not None and elapsed is not None:
            step.ended_at = step.started_at + elapsed

        exec_meta = data.get("execution_metadata")
        if isinstance(exec_meta, Mapping):
            in_tok, out_tok = _node_tokens(exec_meta)
            step.input_tokens = in_tok
            step.output_tokens = out_tok

        outputs = data.get("outputs")
        if self.include_content and outputs is not None:
            step.result = dict(outputs) if isinstance(outputs, Mapping) else outputs

        if (
            node_type == "knowledge-retrieval"
            and step.status == "success"
            and isinstance(outputs, Mapping)
        ):
            self._collect_chunks(outputs.get("result"))
            self._collect_chunks(outputs.get("retriever_resources"))

    def add(self, event: Mapping[str, Any]) -> None:
        kind = event["event"]
        for field in ("workflow_run_id", "task_id", "conversation_id", "message_id"):
            value = event.get(field)
            if value and self._ids.setdefault(field, str(value)) != str(value):
                raise ValueError(
                    f"Dify workflow events belong to different runs ({field})"
                )
        data = event.get("data")
        payload = data if isinstance(data, Mapping) else {}

        if kind == "workflow_started":
            self._saw_workflow_event = True
            wf_id = payload.get("workflow_id")
            if wf_id:
                self._ids.setdefault("workflow_id", str(wf_id))
            created = _as_float(payload.get("created_at"))
            if created is not None:
                self._root.started_at = created
        elif kind == "node_started":
            self._saw_workflow_event = True
            self._upsert_node(payload, terminal=False)
        elif kind == "node_finished":
            self._saw_workflow_event = True
            self._upsert_node(payload, terminal=True)
        elif kind == "text_chunk":
            self._saw_workflow_event = True
            chunk_text = payload.get("text")
            if isinstance(chunk_text, str):
                self._text_chunks.append(chunk_text)
        elif kind in ("message", "agent_message"):
            if isinstance(event.get("answer"), str):
                self._text_chunks.append(event["answer"])
        elif kind == "message_replace":
            if isinstance(event.get("answer"), str):
                self._text_chunks = [event["answer"]]
        elif kind == "workflow_finished":
            self._saw_workflow_event = True
            raw_status = str(payload.get("status") or "")
            self._root.status = _NODE_STATUS.get(raw_status, "incomplete")
            finished = _as_float(payload.get("finished_at"))
            if finished is not None:
                self._root.ended_at = finished
            outputs = payload.get("outputs")
            if isinstance(outputs, Mapping):
                self._outputs = dict(outputs)
            err = payload.get("error")
            if isinstance(err, str) and err:
                self._workflow_error = err
        elif kind == "message_end":
            if self._root.status == "incomplete":
                self._root.status = "success"
            meta = event.get("metadata")
            if isinstance(meta, Mapping):
                in_tok, out_tok = _node_tokens(meta)
                if in_tok is not None:
                    self._root.input_tokens = in_tok
                if out_tok is not None:
                    self._root.output_tokens = out_tok
                self._collect_chunks(meta.get("retriever_resources"))
        elif kind == "error":
            self._root.status = "error"
            code = event.get("code") or event.get("message")
            if code:
                self._workflow_error = str(code)
                self._root.attributes["dify.error_code"] = str(
                    event.get("code", "error")
                )

    def finish(self) -> WorkflowTrace:
        if not self._saw_workflow_event and "workflow_run_id" not in self._ids:
            raise ValueError(
                "Expected Dify workflow events with workflow_run_id or node lifecycle frames"
            )
        run_id = self._ids.get("workflow_run_id") or self._ids.get("task_id")
        if not run_id:
            raise ValueError(
                "A Dify workflow trace requires workflow_run_id or task_id"
            )
        trace_output: Any = None
        if self.include_content:
            trace_output = (
                self._outputs if self._outputs is not None else self.streamed_text
            )
        return WorkflowTrace(
            run_id=run_id,
            steps=[self._root, *self._steps.values()],
            output=trace_output,
            attributes={f"dify.{key}": val for key, val in self._ids.items()},
        )


class DifyWorkflowTraceImporter:
    """Convert decoded SSE frames from a Dify Workflow or Chatflow run to a WorkflowTrace."""

    plugin = Plugin("importer", produces="trace")
    plugin_id = "importer.dify.workflow"
    Config = DifyWorkflowTraceConfig

    def __init__(self, include_content: bool = False):
        self.include_content = DifyWorkflowTraceConfig(
            include_content=include_content
        ).include_content

    def convert(self, source: Iterable[Mapping[str, Any]]) -> WorkflowTrace:
        run = DifyWorkflowRun(include_content=self.include_content)
        for event in source:
            run.add(event)
        return run.finish()
