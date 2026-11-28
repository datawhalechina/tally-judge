from types import SimpleNamespace

import pytest

from tallyjudge import Dataset, Evaluator, create_importer, create_metric

PLUGIN = "importer.deepagents.trace"


def test_recorded_delegation_does_not_invent_a_child_run():
    source = [
        {
            "event": "on_tool_start",
            "name": "task",
            "run_id": "attempt",
            "parent_ids": [],
            "metadata": {"lc_agent_name": "supervisor"},
            "data": {
                "input": {"subagent_type": "researcher", "description": "Find 42"}
            },
        },
        {
            "event": "on_tool_end",
            "name": "task",
            "run_id": "attempt",
            "parent_ids": [],
            "data": {
                "output": {
                    "update": {
                        "private": "omitted",
                        "messages": [
                            {
                                "type": "tool",
                                "tool_call_id": "delegate",
                                "status": "error",
                                "content": "Unknown researcher",
                            }
                        ],
                    }
                }
            },
        },
    ]
    [step] = create_importer(PLUGIN, include_content=True).convert(iter(source)).steps
    assert (step.agent_id, step.status, step.call_id, step.result) == (
        "supervisor",
        "error",
        "delegate",
        "Unknown researcher",
    )
    redacted = create_importer(PLUGIN).convert(source)
    [step] = redacted.steps
    assert (step.arguments, step.result, step.call_id) == (None, None, "delegate")
    assert "researcher" not in redacted.model_dump_json()

    unfinished = create_importer(PLUGIN).convert(source[:1])
    assert unfinished.steps[0].status == "incomplete"
    metric = create_metric("metric.workflow.tool_recall")
    row = {"trace": unfinished.model_dump(), "expected_tools": ["task"]}
    score = (
        Evaluator([metric])
        .run(Dataset.from_records([row]))
        .rows[0]
        .metrics[metric.spec.id]
    )
    assert (score.status, score.error.code) == ("undefined", "incomplete_trace")


def test_reject_empty_export():
    with pytest.raises(ValueError, match="v2 runnable events"):
        create_importer(PLUGIN).convert([])


def test_subagent_tool_reply_is_linked_without_exposing_other_state():
    expected = {
        "type": "tool",
        "tool_call_id": "call",
        "status": "error",
        "content": "Failed lookup",
    }
    unrelated = {**expected, "tool_call_id": "another", "content": "private"}
    root = {
        "event": "on_tool_start",
        "name": "task",
        "run_id": "parent",
        "parent_ids": [],
    }
    child = {
        "event": "on_tool_start",
        "name": "lookup",
        "run_id": "child",
        "parent_ids": ["parent"],
        "metadata": {
            "lc_agent_name": "researcher",
            "lc_subagent_tool_call_id": "delegation",
        },
        "data": {"input": {"type": "tool_call", "id": "call", "args": {}}},
    }
    end = {**child, "event": "on_tool_end"}
    importer = create_importer(PLUGIN, include_content=True)
    update = {"messages": [unrelated, expected], "private": "unused"}
    parent, tool = importer.convert(
        [root, child, {**end, "data": {"output": SimpleNamespace(update=update)}}]
    ).steps
    assert parent.agent_id is None
    assert (tool.parent_id, tool.agent_id, tool.attributes) == (
        "parent",
        "researcher",
        {"deepagents.delegation_call_id": "delegation"},
    )
    assert (tool.status, tool.result, tool.call_id) == (
        "error",
        "Failed lookup",
        "call",
    )
    [_, missing] = importer.convert(
        [
            root,
            child,
            {**end, "data": {"output": SimpleNamespace(update={"private": "unused"})}},
        ]
    ).steps
    assert missing.result is None
    # A normal business tool may return JSON with the same keys as a Command.
    record = {"update": update}
    [_, plain] = importer.convert(
        [root, child, {**end, "data": {"output": record}}]
    ).steps
    assert plain.result == record


@pytest.mark.asyncio
async def test_real_deep_agent_preserves_the_observed_subagent_and_tool_result():
    deepagents = pytest.importorskip("deepagents")
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langchain_core.messages import AIMessage

    class ScriptedChat(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        return order_id

    supervisor = ScriptedChat(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "subagent_type": "researcher",
                            "description": "Lookup order 42.",
                        },
                        "id": "delegate-42",
                    }
                ],
            ),
            AIMessage(content="Done."),
        ]
    )
    researcher = ScriptedChat(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_order",
                        "args": {"order_id": "42"},
                        "id": "lookup-42",
                    }
                ],
            ),
            AIMessage(content="Verified order."),
        ]
    )
    agent = deepagents.create_deep_agent(
        name="supervisor",
        model=supervisor,
        subagents=[
            {
                "name": "researcher",
                "description": "Inspect orders",
                "system_prompt": "Verify the order.",
                "model": researcher,
                "tools": [lookup_order],
            }
        ],
    )
    events = [
        event
        async for event in agent.astream_events(
            {"messages": [{"role": "user", "content": "Check my order."}]}, version="v2"
        )
    ]
    trace = create_importer(PLUGIN, include_content=True).convert(events)
    assert trace.output == "Done."
    delegate, lookup = [s for s in trace.steps if s.kind == "tool"]
    assert (delegate.name, delegate.agent_id, delegate.call_id, delegate.result) == (
        "task",
        "supervisor",
        "delegate-42",
        "Verified order.",
    )
    assert (
        lookup.agent_id,
        lookup.attributes["deepagents.delegation_call_id"],
        lookup.result,
    ) == (
        "researcher",
        delegate.call_id,
        "42",
    )
    [subagent] = [
        s
        for s in trace.steps
        if s.name == "researcher" and s.parent_id == delegate.step_id
    ]
    assert subagent.agent_id == "researcher"
    metric = create_metric("metric.workflow.tool_arguments")
    row = {
        "trace": trace.model_dump(mode="json"),
        "expected_calls": [{"name": "lookup_order", "arguments": {"order_id": "42"}}],
    }
    run = await Evaluator([metric]).arun(Dataset.from_records([row]))
    assert run.rows[0].metrics[metric.spec.id].value == 1.0
    redacted = create_importer(PLUGIN).convert(events)
    assert (
        redacted.output is None
        and "Verify the order." not in redacted.model_dump_json()
    )
    assert all(s.result is None and s.arguments is None for s in redacted.steps)
