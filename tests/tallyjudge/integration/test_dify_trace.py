import pytest

from tallyjudge import Dataset, Evaluator, create_importer, create_metric


def frame(event, **data):
    return {
        "event": event,
        "conversation_id": "conversation-42",
        "message_id": "message-42",
        "task_id": "task-42",
        **data,
    }


def native_tool(status, **data):
    return frame(
        "agent_thought",
        id="thought-1",
        tool="lookup_order",
        tool_activity={
            "id": "run-1:call-1",
            "run_id": "run-1",
            "tool_call_id": "call-1",
            "tool_name": "lookup_order",
            "status": status,
        },
        **data,
    )


def test_dify_native_tool_snapshots_are_one_call_and_score_the_actual_arguments():
    events = [
        frame("agent_thought", id="thinking", thought="private reasoning"),
        native_tool("started", tool_input='{"order'),
        native_tool("running", tool_input='{"order_id":"42"}'),
        native_tool("succeeded", observation='{"paid":true}'),
        frame("agent_message", answer="Order "),
        frame("agent_message", answer="42"),
        frame("message", answer="Order 42 is paid."),
        frame(
            "message_end",
            metadata={"usage": {"prompt_tokens": 15, "completion_tokens": 7}},
        ),
    ]
    trace = create_importer("importer.dify.trace", include_content=True).convert(
        iter(events)
    )
    turn, tool = trace.steps
    assert (trace.run_id, trace.output, turn.status) == (
        "task-42",
        "Order 42 is paid.",
        "success",
    )
    assert trace.attributes["dify.conversation_id"] == "conversation-42"
    assert (tool.name, tool.call_id, tool.parent_id, tool.status) == (
        "lookup_order",
        "call-1",
        turn.step_id,
        "success",
    )
    assert (tool.arguments, tool.result) == ({"order_id": "42"}, {"paid": True})
    assert "private reasoning" not in trace.model_dump_json()
    metric = create_metric("metric.workflow.tool_arguments")
    cases = Dataset.from_records(
        [
            {
                "expected_calls": [
                    {"name": "lookup_order", "arguments": {"order_id": "42"}}
                ],
                "trace": trace.model_dump(mode="json"),
            }
        ]
    )
    score = Evaluator([metric]).run(cases).rows[0].metrics[metric.spec.id]
    assert (score.status, score.value) == ("success", 1.0)

    private = create_importer("importer.dify.trace").convert(events)
    assert (private.output, private.steps[1].arguments, private.steps[1].result) == (
        None,
        None,
        None,
    )


def test_dify_legacy_tool_observations_keep_unknown_outcomes():
    events = [
        frame(
            "agent_thought",
            id="step-2",
            tool="lookup;refund",
            tool_input='{"lookup":{"id":42},"refund":{"amount":2}}',
            observation='{"lookup":"order found","refund":"success"}',
        ),
        frame("agent_message", answer="First "),
        frame("agent_message", answer="reply."),
        frame("message_end"),
    ]
    trace = create_importer("importer.dify.trace", include_content=True).convert(events)
    assert trace.output == "First reply."
    assert [(s.name, s.status, s.arguments, s.result) for s in trace.steps[1:]] == [
        ("lookup", "incomplete", {"id": 42}, "order found"),
        ("refund", "incomplete", {"amount": 2}, "success"),
    ]
    metric = create_metric("metric.workflow.tool_recall")
    sample = {"expected_tools": ["refund"], "trace": trace.model_dump(mode="json")}
    score = (
        Evaluator([metric])
        .run(Dataset.from_records([sample]))
        .rows[0]
        .metrics[metric.spec.id]
    )
    assert (score.status, score.error.code) == ("undefined", "incomplete_trace")


@pytest.mark.parametrize(
    "source_status,status",
    [("failed", "error"), ("not_executed", "skipped"), ("cancelled", "cancelled")],
)
def test_explicit_native_outcomes(source_status, status):
    trace = create_importer("importer.dify.trace").convert(
        [native_tool(source_status), frame("message_end")]
    )
    assert trace.steps[1].status == status


def test_dify_replacement_interruption_and_error():
    importer = create_importer("importer.dify.trace", include_content=True)
    prefix = [
        frame("agent_message", answer="Original"),
        frame("message_replace", answer="Moderated"),
    ]
    interrupted = importer.convert(prefix)
    assert (interrupted.output, interrupted.steps[0].status) == (
        "Moderated",
        "incomplete",
    )
    failed = importer.convert(
        [*prefix, frame("error", code="agent_run_limit_exceeded")]
    )
    assert failed.steps[0].status == "error"
    assert failed.steps[0].attributes["dify.error_code"] == "agent_run_limit_exceeded"


def test_dify_requires_events_from_one_agent_turn():
    importer = create_importer("importer.dify.trace")
    with pytest.raises(ValueError, match="different turns"):
        importer.convert(
            [
                frame("agent_message", answer="Hello"),
                frame("message_end", message_id="other"),
            ]
        )
    with pytest.raises(ValueError, match="task_id or message_id"):
        importer.convert([{"event": "ping"}])
    with pytest.raises(ValueError, match="workflow run"):
        importer.convert([frame("workflow_started", workflow_run_id="workflow")])
