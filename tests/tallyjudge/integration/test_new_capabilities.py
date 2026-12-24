import json
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from tallyjudge import (
    Dataset,
    Evaluator,
    create_importer,
    create_metric,
    create_runner,
    experiment,
)
from tallyjudge.sdk.errors import PluginError


class OrderItem(BaseModel):
    sku: str = Field(min_length=2)
    qty: int = Field(ge=1)


class OrderPayload(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d+$")
    status: Literal["paid", "refunded"]
    coords: tuple[str, int] = ("A", 1)
    items: list[OrderItem] = Field(min_length=1)


def test_json_schema_metric_validates_syntax_and_pydantic_defs():
    syntax_only = create_metric("metric.data.json_schema")
    fenced_metric = create_metric(
        "metric.data.json_schema",
        json_schema={
            **OrderPayload.model_json_schema(),
            "additionalProperties": False,
        },
        allow_markdown_fence=True,
    )
    assert syntax_only.config_snapshot() != fenced_metric.config_snapshot()

    valid_json = json.dumps(
        {
            "order_id": "ORD-42",
            "status": "paid",
            "coords": ["B", 7],
            "items": [{"sku": "BK-1", "qty": 2}],
        }
    )
    cases = Dataset.from_records(
        [
            {"case_id": "ok", "response": f"```json\n{valid_json}```"},
            {"case_id": "broken", "response": "{not json"},
            {
                "case_id": "bad_tuple",
                "response": json.dumps(
                    {
                        "order_id": "ORD-42",
                        "status": "paid",
                        "coords": ["B", "not_int"],
                        "items": [{"sku": "BK-1", "qty": 2}],
                    }
                ),
            },
            {
                "case_id": "bool_as_int",
                "response": json.dumps(
                    {
                        "order_id": "ORD-42",
                        "status": "paid",
                        "items": [{"sku": "BK-1", "qty": True}],
                    }
                ),
            },
            {
                "case_id": "extra_prop",
                "response": json.dumps(
                    {
                        "order_id": "ORD-42",
                        "status": "paid",
                        "items": [{"sku": "BK-1", "qty": 1}],
                        "unexpected": 1,
                    }
                ),
            },
        ]
    )
    run = Evaluator([fenced_metric]).run(cases)
    key = fenced_metric.spec.id
    assert run.row_for("ok").metrics[key].value == 1.0
    assert run.row_for("ok").metrics[key].reason is None
    assert run.row_for("ok").metrics[key].details == {
        "valid_json": True,
        "errors": [],
    }
    assert run.row_for("broken").metrics[key].value == 0.0
    assert run.row_for("broken").metrics[key].reason.startswith("$: invalid JSON:")
    assert run.row_for("broken").metrics[key].details["valid_json"] is False
    assert run.row_for("bad_tuple").metrics[key].value == 0.0
    assert (
        run.row_for("bad_tuple").metrics[key].details["errors"][0]["path"]
        == "$.coords[1]"
    )
    assert run.row_for("bool_as_int").metrics[key].value == 0.0
    assert run.row_for("bool_as_int").metrics[key].details["errors"][0]["path"] == (
        "$.items[0].qty"
    )
    assert run.row_for("extra_prop").metrics[key].value == 0.0

    syntax_run = Evaluator([syntax_only]).run(
        Dataset.from_records([{"case_id": "plain", "response": '{"a": 1}'}])
    )
    assert syntax_run.row_for("plain").metrics[key].value == 1.0

    with pytest.raises(PluginError):
        create_metric(
            "metric.data.json_schema", json_schema={"type": "unsupported_type"}
        )


def test_openai_messages_trace_importer_handles_retries_redaction_and_files(tmp_path):
    messages = [
        {"role": "user", "content": "Refund order 42."},
        {
            "role": "assistant",
            "model": "gpt-4.1",
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_order",
                        "arguments": '{"order_id": "42"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "is_error": True,
            "content": "temporary db timeout",
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "lookup_order",
                        "arguments": '{"order_id": "42"}',
                    },
                },
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "issue_refund",
                        "arguments": '{"order_id": "42", "amount": 99}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": '{"order_id": "42", "amount": 99}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_3",
            "content": '{"refund_id": "rf_1"}',
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Refund rf_1 issued."}],
        },
    ]
    log_path = tmp_path / "chat-42.json"
    log_path.write_text(
        json.dumps({"id": "conv-42", "messages": messages}), encoding="utf-8"
    )

    redacted = create_importer("importer.openai.messages_trace").convert(messages)
    assert redacted.output is None
    assert all(s.arguments is None and s.result is None for s in redacted.steps)

    full = create_importer(
        "importer.openai.messages_trace", include_content=True
    ).convert(log_path)
    assert full.run_id == "conv-42"
    assert full.output == "Refund rf_1 issued."
    tool_steps = [s for s in full.steps if s.kind == "tool"]
    assert [(s.name, s.status) for s in tool_steps] == [
        ("lookup_order", "error"),
        ("lookup_order", "success"),
        ("issue_refund", "success"),
    ]

    metrics = [
        create_metric("metric.workflow.tool_arguments"),
        create_metric("metric.workflow.step_efficiency"),
    ]
    sample = {
        "case_id": "conv-42",
        "trace": full.model_dump(mode="json"),
        "expected_tools": ["lookup_order", "issue_refund"],
        "expected_calls": [
            {"name": "lookup_order", "arguments": {"order_id": "42"}},
            {"name": "issue_refund", "arguments": {"order_id": "42", "amount": 99}},
        ],
    }
    scored = Evaluator(metrics).run(Dataset.from_records([sample])).row_for("conv-42")
    assert scored.metrics["metric.workflow.tool_arguments"].value == 1.0
    assert scored.metrics["metric.workflow.step_efficiency"].value == pytest.approx(
        2 / 3
    )

    # Unanswered tool_calls remain incomplete so workflow metrics return undefined
    unanswered = messages[:2]
    inc_trace = create_importer("importer.openai.messages_trace").convert(unanswered)
    inc_score = (
        Evaluator([create_metric("metric.workflow.tool_recall")])
        .run(
            Dataset.from_records(
                [
                    {
                        "trace": inc_trace.model_dump(mode="json"),
                        "expected_tools": ["lookup_order"],
                    }
                ]
            )
        )
        .rows[0]
        .metrics["metric.workflow.tool_recall"]
    )
    assert (inc_score.status, inc_score.error.code) == ("undefined", "incomplete_trace")

    # OpenAI Responses API / Agents SDK to_input_list() items & empty string "" args
    agents_sdk_items = {
        "id": "resp_99",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {
                "type": "function_call",
                "call_id": "call_ping",
                "name": "ping_clock",
                "arguments": "",
            },
            {
                "type": "function_call_output",
                "call_id": "call_ping",
                "output": '{"ok": true}',
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Clock OK."}],
            },
        ],
    }
    resp_trace = create_importer(
        "importer.openai.messages_trace", include_content=True
    ).convert(agents_sdk_items)
    assert resp_trace.run_id == "resp_99"
    assert resp_trace.output == "Clock OK."
    ping_step = next(s for s in resp_trace.steps if s.kind == "tool")
    assert (ping_step.name, ping_step.status, ping_step.arguments) == (
        "ping_clock",
        "success",
        {},
    )


@pytest.mark.asyncio
async def test_dify_workflow_runner_and_importer(monkeypatch):
    httpx = pytest.importorskip("httpx")

    def workflow_sse(query: str) -> bytes:
        common = {"task_id": "t-1", "workflow_run_id": "wf-run-9"}
        if query == "fail":
            frames = [
                {
                    **common,
                    "event": "workflow_finished",
                    "data": {"status": "failed", "error": "node crashed"},
                }
            ]
        else:
            frames = [
                {
                    **common,
                    "event": "workflow_started",
                    "data": {"workflow_id": "wf-1", "created_at": 100},
                },
                {
                    **common,
                    "event": "node_finished",
                    "data": {
                        "id": "n-ret",
                        "node_id": "kr_1",
                        "node_type": "knowledge-retrieval",
                        "title": "KB Search",
                        "status": "succeeded",
                        "outputs": {
                            "result": [
                                {
                                    "content": "签收7天内可退。",
                                    "metadata": {"segment_id": "seg-7"},
                                }
                            ]
                        },
                    },
                },
                {
                    **common,
                    "event": "node_started",
                    "data": {
                        "id": "n-tool",
                        "node_id": "tool_1",
                        "node_type": "tool",
                        "title": "lookup_policy",
                        "inputs": {"code": "R7"},
                        "created_at": 101,
                    },
                },
                {
                    **common,
                    "event": "node_finished",
                    "data": {
                        "id": "n-tool",
                        "node_id": "tool_1",
                        "node_type": "tool",
                        "title": "lookup_policy",
                        "status": "succeeded",
                        "inputs": {"code": "R7"},
                        "outputs": {"days": 7},
                        "elapsed_time": 0.5,
                    },
                },
                {
                    **common,
                    "event": "workflow_finished",
                    "data": {
                        "status": "succeeded",
                        "outputs": {"answer": f"{query}:7天", "meta": "ok"},
                        "finished_at": 102,
                    },
                },
            ]
        return (
            "event: ping\n\n"
            + "".join(f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in frames)
        ).encode("utf-8")

    seen_requests = []
    client_cls = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_requests.append((request.url.path, request.headers["Authorization"], body))
        if request.url.path.endswith("/chat-messages"):
            cf_frames = [
                {
                    "event": "workflow_started",
                    "task_id": "t-cf",
                    "workflow_run_id": "wf-cf-1",
                    "data": {"workflow_id": "w-cf", "created_at": 200},
                },
                {
                    "event": "message",
                    "task_id": "t-cf",
                    "message_id": "m-cf",
                    "conversation_id": "conv-cf-1",
                    "answer": f"CF:{body['query']}",
                },
                {
                    "event": "workflow_finished",
                    "task_id": "t-cf",
                    "workflow_run_id": "wf-cf-1",
                    "data": {
                        "status": "succeeded",
                        "outputs": {"answer": f"CF:{body['query']}"},
                        "finished_at": 201,
                    },
                },
                {
                    "event": "message_end",
                    "task_id": "t-cf",
                    "message_id": "m-cf",
                    "conversation_id": "conv-cf-1",
                    "metadata": {
                        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                        "retriever_resources": [
                            {"segment_id": "seg-cf", "content": "Chatflow chunk"}
                        ],
                    },
                },
            ]
            content = "".join(
                f"data: {json.dumps(f, ensure_ascii=False)}\n\n" for f in cf_frames
            ).encode("utf-8")
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=content
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=workflow_sse(body["inputs"]["question"]),
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client_cls(transport=transport, **kw)
    )
    monkeypatch.setenv("DIFY_API_KEY", "wf-secret")

    runner = create_runner(
        "runner.dify.workflow",
        base_url="https://dify.example/v1",
        input_field="question",
        output_key="answer",
        include_trace=True,
        include_content=True,
    )
    ds = Dataset.from_records(
        [
            {
                "case_id": "ok",
                "user_input": "退货期限",
                "inputs": {"channel": "app"},
                "reference": "退货期限:7天",
                "reference_context_ids": ["seg-7"],
                "expected_calls": [
                    {"name": "lookup_policy", "arguments": {"code": "R7"}}
                ],
            },
            {
                "case_id": "bad",
                "user_input": "fail",
                "reference": "ignored",
                "reference_context_ids": ["seg-7"],
                "expected_calls": [
                    {"name": "lookup_policy", "arguments": {"code": "R7"}}
                ],
            },
        ]
    )
    metrics = [
        create_metric("metric.text.exact_match"),
        create_metric("metric.retrieval.id_context_recall"),
        create_metric("metric.workflow.tool_arguments"),
    ]
    result = await experiment(runner).arun(ds, metrics=metrics)
    ok_row = result.row_for("ok")
    assert ok_row.task.status == "success"
    assert ok_row.task.output["retrieved_contexts"] == ["签收7天内可退。"]
    assert ok_row.task.output["retrieved_context_ids"] == ["seg-7"]
    assert all(s.value == 1.0 for s in ok_row.metrics.values())
    assert seen_requests[0] == (
        "/v1/workflows/run",
        "Bearer wf-secret",
        {
            "inputs": {"channel": "app", "question": "退货期限"},
            "user": "tallyjudge",
            "response_mode": "streaming",
        },
    )
    assert result.row_for("bad").task.status == "error"

    # Multi-field End node without output_key preserves full structured JSON
    struct_runner = create_runner(
        "runner.dify.workflow",
        base_url="https://dify.example/v1",
        input_field="question",
    )
    struct_out = await struct_runner({"user_input": "退货期限"})
    assert json.loads(struct_out["response"]) == {
        "answer": "退货期限:7天",
        "meta": "ok",
    }

    # Chatflow mode (/chat-messages) with message_end retriever_resources & conversation_id
    cf_runner = create_runner(
        "runner.dify.workflow",
        base_url="https://dify.example/v1",
        app_mode="chatflow",
        include_trace=True,
    )
    cf_out = await cf_runner({"user_input": "你好", "inputs": {"lang": "zh"}})
    assert cf_out["response"] == "CF:你好"
    assert cf_out["conversation_id"] == "conv-cf-1"
    assert cf_out["retrieved_context_ids"] == ["seg-cf"]
    assert cf_out["retrieved_contexts"] == ["Chatflow chunk"]


@pytest.mark.asyncio
async def test_ragflow_and_fastgpt_runners_extract_deduplicated_citations(monkeypatch):
    httpx = pytest.importorskip("httpx")
    client_cls = httpx.AsyncClient
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append((str(request.url), request.headers["Authorization"], body))
        if request.url.path.endswith("/sessions"):
            return httpx.Response(
                200,
                json={"code": 0, "data": {"id": "auto-sess-1"}},
            )
        if "/api/v1/chats/" in request.url.path:
            assert body.get("session_id"), (
                "RAGFlow requires session_id to process question"
            )
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "answer": "周一闭馆",
                        "session_id": body["session_id"],
                        "reference": {
                            "chunks": {
                                "0": {"chunk_id": "ck-1", "content": "每周一闭馆维护。"}
                            }
                        },
                    },
                },
            )
        # FastGPT response with duplicate quote across datasetSearchNode and chatNode
        quote = {
            "id": "fg-chunk-1",
            "q": "闭馆日？",
            "a": "每周一闭馆。",
        }
        return httpx.Response(
            200,
            json={
                "id": "resp-1",
                "choices": [{"message": {"role": "assistant", "content": "周一闭馆"}}],
                "responseData": [
                    {"moduleType": "datasetSearchNode", "quoteList": [quote]},
                    {"moduleType": "chatNode", "quoteList": [quote]},
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client_cls(transport=transport, **kw)
    )
    monkeypatch.setenv("RAGFLOW_API_KEY", "rf-key")
    monkeypatch.setenv("FASTGPT_API_KEY", "fg-key")

    metrics = [
        create_metric("metric.text.exact_match"),
        create_metric("metric.retrieval.id_context_recall"),
    ]

    # 1. RAGFlow runner (omitting session_id auto-creates isolated session; base_url with /api/v1 works)
    rf_runner = create_runner(
        "runner.ragflow.chat",
        base_url="http://ragflow.local:9380/api/v1/",
        chat_id="assistant-1",
    )
    rf_ds = Dataset.from_records(
        [
            {
                "case_id": "r1",
                "user_input": "哪天闭馆？",
                "reference": "周一闭馆",
                "reference_context_ids": ["ck-1"],
            }
        ]
    )
    rf_res = await experiment(rf_runner).arun(rf_ds, metrics=metrics)
    rf_row = rf_res.row_for("r1")
    assert rf_row.task.output == {
        "response": "周一闭馆",
        "session_id": "auto-sess-1",
        "retrieved_contexts": ["每周一闭馆维护。"],
        "retrieved_context_ids": ["ck-1"],
    }
    assert all(s.value == 1.0 for s in rf_row.metrics.values())

    # 2. FastGPT runner (base_url ending in /api normalizes cleanly to /api/v1/chat/completions)
    fg_runner = create_runner(
        "runner.fastgpt.chat", base_url="http://fastgpt.local:3000/api", app_id="app-7"
    )
    fg_ds = Dataset.from_records(
        [
            {
                "case_id": "f1",
                "user_input": "哪天闭馆？",
                "variables": {"dept": "lib"},
                "reference": "周一闭馆",
                "reference_context_ids": ["fg-chunk-1"],
            }
        ]
    )
    fg_res = await experiment(fg_runner).arun(fg_ds, metrics=metrics)
    fg_row = fg_res.row_for("f1")
    assert fg_row.task.output == {
        "response": "周一闭馆",
        "response_id": "resp-1",
        "retrieved_contexts": ["闭馆日？\n每周一闭馆。"],
        "retrieved_context_ids": ["fg-chunk-1"],
    }
    assert all(s.value == 1.0 for s in fg_row.metrics.values())
