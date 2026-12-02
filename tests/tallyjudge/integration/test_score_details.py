import json

import pytest
from pydantic import TypeAdapter, ValidationError

from tallyjudge import (
    Dataset,
    Evaluator,
    RunResult,
    compare_runs,
    create_cache_backend,
    create_language_model,
    create_metric,
    create_storage_backend,
    numeric_metric,
)
from tallyjudge.sdk import MetricBase, MetricResult, MetricSpec
from tallyjudge.sdk.dataset import canonical_sha256
from tallyjudge.sdk.errors import InputValidationError

FAITH = "metric.rag.faithfulness"
ROW = {
    "user_input": "图书馆什么时候开放？",
    "response": "工作日上午九点开放，周末也开放。",
    "retrieved_contexts": ["图书馆公告：工作日上午九点开放。"],
}


def _judge(client, statements, verdicts):
    client.chat_reply(json.dumps({"statements": statements}))
    client.chat_reply(
        json.dumps(
            {
                "statements": [
                    {"statement": statement, "reason": f"理由{i}", "verdict": verdict}
                    for i, (statement, verdict) in enumerate(verdicts)
                ]
            }
        )
    )
    return create_language_model(
        "model.openai_compatible.chat_completions", client=client, model="judge"
    )


@pytest.mark.asyncio
async def test_faithfulness_names_the_unsupported_statement_and_survives_storage(
    client, tmp_path
):
    store = create_storage_backend("storage.local.jsonl", root=tmp_path)
    judge = _judge(
        client, ["工作日九点开放", "周末开放"], [("周末开放", 0), ("工作日九点开放", 1)]
    )
    metric = create_metric(FAITH, llm=judge)
    result = await Evaluator([metric], backend=store).arun(Dataset.from_records([ROW]))
    expected = [
        {"statement": "工作日九点开放", "supported": True, "reason": "理由1"},
        {"statement": "周末开放", "supported": False, "reason": "理由0"},
    ]
    score = store.load_run(result.run_id).rows[0].metrics[FAITH]
    assert score.value == 0.5 and score.details == {"statements": expected}
    assert result.metrics[FAITH]["revision"] == "2"
    assert result.metrics[FAITH]["config_snapshot"]["verdict_matching"] == "statement"


@pytest.mark.asyncio
async def test_faithfulness_rejects_a_verdict_count_that_differs_from_the_statements(
    client,
):
    metric = create_metric(FAITH, llm=_judge(client, ["A", "B"], [("A", 1)]))
    result = await Evaluator([metric]).arun(Dataset.from_records([ROW]))
    score = result.rows[0].metrics[FAITH]
    assert (score.status, score.error.code) == ("error", "verdict_count")


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong", ["A", "other"])
async def test_faithfulness_requires_one_verdict_for_each_original_statement(
    client, wrong
):
    judge = _judge(client, ["A", "B"], [("A", 1), (wrong, 1)])
    metric = create_metric(FAITH, llm=judge)
    result = await Evaluator([metric]).arun(Dataset.from_records([ROW]))
    score = result.rows[0].metrics[FAITH]
    assert (score.status, score.value, score.error.code) == (
        "error",
        None,
        "verdict_statement_mismatch",
    )


@pytest.mark.asyncio
async def test_faithfulness_matches_repeated_statements_by_occurrence(client):
    judge = _judge(client, ["A", "B", "A"], [("B", 1), ("A", 0), ("A", 1)])
    metric = create_metric(FAITH, llm=judge)
    score = await metric.ascore_inputs(ROW)
    assert score.value == pytest.approx(2 / 3)
    assert score.details["statements"] == [
        {"statement": "A", "supported": False, "reason": "理由1"},
        {"statement": "B", "supported": True, "reason": "理由0"},
        {"statement": "A", "supported": True, "reason": "理由2"},
    ]
    assert metric.config_snapshot()["verdict_matching"] == "statement"
    assert (
        "verdict_matching"
        not in create_metric(FAITH, llm=judge, revision="1").config_snapshot()
    )


def test_details_must_be_a_json_object():
    class Evidence(MetricBase):
        spec = MetricSpec("metric.test.evidence", "1", {"response": str})

        async def ascore(self, response):
            return MetricResult(1.0, details={"seen": {response}})

    result = Evaluator([Evidence()]).run(Dataset.from_records([{"response": "a"}]))
    assert result.rows[0].metrics["metric.test.evidence"].status == "invalid_output"


def test_scores_without_details_keep_the_export_compact_and_version_3_still_loads():
    @numeric_metric("metric.test.plain", revision="1")
    def plain(response: str) -> float:
        return 1.0

    data = Evaluator([plain()]).run(Dataset.from_records([{"response": "a"}])).to_dict()
    assert "details" not in data["rows"][0]["metrics"]["metric.test.plain"]
    data["schema_version"] = 3
    restored = RunResult.from_dict(data)
    assert restored.schema_version == 4
    assert restored.rows[0].metrics["metric.test.plain"].details is None


@pytest.mark.asyncio
async def test_conversation_criterion_digest_in_storage_cache_and_comparison(
    client, tmp_path
):
    key = "metric.conversation.criteria"
    rule = "Check the order number before making a change."
    judge = create_language_model(
        "model.openai_compatible.chat_completions", client=client, model="judge"
    )
    store = create_storage_backend("storage.local.jsonl", root=tmp_path)
    cache = create_cache_backend(
        "cache.local.sqlite", path=tmp_path / "scores.sqlite", namespace="orders"
    )
    data = Dataset.from_records(
        [{"messages": [{"role": "user", "content": "Order 42"}]}]
    )

    def evaluator(criterion):
        metric = create_metric(key, llm=judge, criteria=criterion)
        return Evaluator([metric], backend=store, cache=cache)

    client.chat_reply('{"verdict": 1, "reason": "OK"}')
    first = await evaluator(rule).arun(data)
    stored = store.load_run(first.run_id)
    snapshot = stored.metrics[key]["config_snapshot"]
    assert snapshot["criteria_sha256"] == canonical_sha256(rule)
    assert rule not in stored.to_json() and "criteria" not in snapshot
    assert rule in client.calls[0][1]["messages"][0]["content"]
    repeated = await evaluator(rule).arun(data)
    assert repeated.rows[0].metrics[key].cache_hit
    client.chat_reply('{"verdict": 0, "reason": "Missing"}')
    changed = await evaluator("Require a refund receipt.").arun(data)
    assert changed.rows[0].metrics[key].value == 0.0
    assert not changed.rows[0].metrics[key].cache_hit and len(client.calls) == 2

    old = stored.to_dict()
    old_snapshot = old["metrics"][key]["config_snapshot"]
    del old_snapshot["criteria_sha256"]
    old_snapshot["criteria"] = rule
    diff = compare_runs(RunResult.from_dict(old), stored).rows[0].metrics[key]
    assert diff.changes == ("config_snapshot",) and diff.delta is None


@pytest.mark.asyncio
async def test_conversation_judge_reads_every_turn_of_a_multi_turn_dialogue(
    client, monkeypatch
):
    client.chat_reply(json.dumps({"reason": "第二轮直接修改了地址", "verdict": 0}))
    judge = create_language_model(
        "model.openai_compatible.chat_completions", client=client, model="judge"
    )
    metric = create_metric(
        "metric.conversation.criteria",
        llm=judge,
        criteria="助手在修改订单之前先确认订单号。",
    )
    messages = [
        {"content": "帮我改收货地址", "role": "user"},
        {"role": "assistant", "content": "已改好"},
        {"role": "user", "content": "谢谢"},
    ]
    checks = []
    validate = TypeAdapter.validate_python

    def count_validation(adapter, value, **kwargs):
        if value == messages:
            checks.append(adapter)
        return validate(adapter, value, **kwargs)

    monkeypatch.setattr(TypeAdapter, "validate_python", count_validation)
    invalid = [
        [],
        [{"role": "visitor", "content": "x"}],
        [{"role": "user", "content": 3}],
        [{"role": "user", "content": "x", "extra": "x"}],
    ]
    result = await Evaluator([metric]).arun(
        Dataset.from_records(
            [{"messages": history} for history in [messages, *invalid]]
        )
    )
    judged, *rejected = (row.metrics[metric.spec.id] for row in result.rows)
    assert (judged.value, judged.reason) == (0.0, "第二轮直接修改了地址")
    assert (
        judged.inputs_sha256
        == "38db9b713b6f3797a0c8fcedb552f1eeaa18e2d31f06a5d99bad52b14f9d9160"
    )
    assert all(
        (item.status, item.error.field) == ("error", "messages") for item in rejected
    )
    prompt = client.calls[0][1]["messages"][0]["content"]
    assert "帮我改收货地址" in prompt and "谢谢" in prompt and len(client.calls) == 1
    assert len(checks) == 1
    client.chat_reply(json.dumps({"reason": "第二轮直接修改了地址", "verdict": 0}))
    direct = await metric.ascore_inputs({"messages": messages})
    assert direct.value == judged.value
    assert len(checks) == 2
    assert client.calls[1][1]["messages"][0]["content"] == prompt
    for history in invalid:
        with pytest.raises(InputValidationError):
            await metric.ascore_inputs({"messages": history})
        with pytest.raises(ValidationError):
            await metric.ascore(messages=history)
    client.chat_reply(json.dumps({"reason": "第二轮直接修改了地址", "verdict": 0}))
    assert (await metric.ascore(messages=messages)).value == judged.value
    assert len(checks) == 3
    assert len(client.calls) == 3
    assert client.calls[2][1]["messages"][0]["content"] == prompt
