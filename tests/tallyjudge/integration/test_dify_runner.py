import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tallyjudge import Dataset, create_metric, create_runner, experiment

httpx = pytest.importorskip("httpx")


def turn_data(query):
    common = {"conversation_id": "chat-42", "task_id": "task-1", "message_id": "msg-1"}
    events = [
        {"event": "agent_message", "answer": "draft"},
        {
            "event": "agent_thought",
            "id": "thought-1",
            "tool": "lookup",
            "tool_input": '{"order_id":"42"}',
            "observation": "order found",
            "tool_activity": {
                "id": "r:t1",
                "run_id": "r",
                "tool_call_id": "t1",
                "tool_name": "lookup",
                "status": "succeeded",
            },
        },
        {"event": "message", "answer": query.upper()},
        {"event": "message_end"},
    ]
    if query == "cut":
        events = events[:1]
    elif query == "failed":
        events = [{"event": "error", "code": "agent_run_limit_exceeded"}]
    elif query == "no answer":
        events = events[-1:]
    elif query == "again":
        # An answer-only run can score even when tool execution details are unavailable.
        events[1] = {"event": "agent_thought", "tool": "lookup"}
    return (
        "event: ping\n\n"
        + "".join(f"data: {json.dumps(common | event)}\n\n" for event in events)
    ).encode()


@pytest.fixture
def dify_server(monkeypatch):
    requests = []

    class DifyHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], payload))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(turn_data(payload["query"]))

        def log_message(self, *args):
            pass

    monkeypatch.setenv("DIFY_API_KEY", "example-key")
    with HTTPServer(("127.0.0.1", 0), DifyHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/", requests
        finally:
            server.shutdown()
            thread.join()


def test_dify_runner_scores_streamed_final_answer_and_isolates_sessions(dify_server):
    url, requests = dify_server
    runner = create_runner("runner.dify.agent", base_url=url, user="support-eval")
    rows = Dataset.from_records(
        [
            {"case_id": "new", "user_input": "ping", "reference": "PING"},
            {
                "case_id": "resume",
                "user_input": "again",
                "reference": "AGAIN",
                "conversation_id": "known-chat",
                "inputs": {"tier": "standard"},
            },
        ]
    )
    exact = create_metric("metric.text.exact_match")
    run = experiment(runner).run(rows, metrics=[exact])
    assert {row.case_id: row.metrics[exact.spec.id].value for row in run.rows} == {
        "new": 1.0,
        "resume": 1.0,
    }
    assert run.row_for("new").task.output == {
        "response": "PING",
        "conversation_id": "chat-42",
    }
    common = {"response_mode": "streaming", "user": "support-eval"}
    assert all(
        (path, auth) == ("/v1/chat-messages", "Bearer example-key")
        for path, auth, _ in requests
    )
    assert {payload["query"]: payload for _, _, payload in requests} == {
        "ping": common | {"query": "ping", "inputs": {}},
        "again": common
        | {
            "query": "again",
            "inputs": {"tier": "standard"},
            "conversation_id": "known-chat",
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("include_content", [False, True])
async def test_dify_runner_can_return_the_imported_trace(dify_server, include_content):
    runner = create_runner(
        "runner.dify.agent",
        base_url=dify_server[0],
        include_trace=True,
        include_content=include_content,
    )
    metric = create_metric("metric.workflow.tool_arguments")
    cases = Dataset.from_records(
        [
            {
                "user_input": "ping",
                "expected_calls": [{"name": "lookup", "arguments": {"order_id": "42"}}],
            }
        ]
    )
    row = (await experiment(runner).arun(cases, metrics=[metric])).rows[0]
    output = row.task.output
    assert output["response"] == "PING"
    assert output["trace"]["steps"][0]["status"] == "success"
    assert output["trace"]["output"] == ("PING" if include_content else None)
    tool = output["trace"]["steps"][1]
    assert tool["name"] == "lookup" and tool["status"] == "success"
    assert tool["arguments"] == ({"order_id": "42"} if include_content else None)
    score = row.metrics[metric.spec.id]
    if include_content:
        assert (score.status, score.value) == ("success", 1.0)
    else:
        assert (score.status, score.error.code) == (
            "undefined",
            "arguments_not_recorded",
        )


def test_dify_does_not_score_a_partial_or_failed_answer(dify_server):
    runner = create_runner("runner.dify.agent", base_url=dify_server[0])
    exact = create_metric("metric.text.exact_match")
    rows = Dataset.from_records(
        [
            {"user_input": query, "reference": "draft"}
            for query in ("cut", "failed", "no answer")
        ]
    )
    run = experiment(runner).run(rows, metrics=[exact])
    assert all(row.task.status == "error" for row in run.rows)
    assert all(row.metrics[exact.spec.id].status == "not_started" for row in run.rows)


@pytest.mark.asyncio
async def test_cancelling_a_dify_call_closes_the_stream(monkeypatch):
    reading, closed = asyncio.Event(), asyncio.Event()

    class OpenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"event: ping\n\n"
            reading.set()
            await asyncio.Future()

        async def aclose(self):
            closed.set()

    client_type = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=OpenStream()))
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client_type(transport=transport, **kwargs),
    )
    monkeypatch.setenv("DIFY_API_KEY", "example-key")
    runner = create_runner("runner.dify.agent", base_url="https://dify.test/v1")
    task = asyncio.create_task(runner({"user_input": "ping"}))
    await asyncio.wait_for(reading.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
