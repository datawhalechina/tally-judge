import asyncio
import json
from types import SimpleNamespace

import pytest

from tallyjudge import (
    Dataset,
    Evaluator,
    MetricBinding,
    RunCollector,
    create_cache_backend,
    create_language_model,
    create_metric,
)
from tallyjudge.registry import registry
from tallyjudge.sdk.errors import PluginError

ROW = {
    "case_id": "example",
    "user_input": "question",
    "response": "answer",
    "reference": "gold",
    "retrieved_contexts": ["first", "second"],
}
FIRST_REPLIES = [
    ("context_entity_recall", {"entities": ["x"]}),
    ("factual_correctness", {"claims": ["x"]}),
    ("noise_sensitivity", {"statements": ["x"]}),
    ("answer_accuracy", {"rating": 4}),
    ("context_relevance", {"rating": 2}),
    ("response_groundedness", {"rating": 2}),
]


def model(client, name="diagnostic"):
    return create_language_model(
        "model.openai_compatible.chat_completions",
        client=client,
        model=name,
        endpoint_id="diagnostic-fixture",
        temperature=0.0,
        structured_retries=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "finish", "retries", "code", "attempts"),
    [
        ("{}", "content_filter", 0, "refusal", 1),
        ("{}", "length", 1, "truncated", 1),
        ("not JSON", "stop", 0, "invalid_json", 1),
        ("{}", "stop", 1, "schema_validation", 2),
    ],
)
async def test_second_judge_propagates_model_failure(
    client, body, finish, retries, code, attempts
):
    judge = create_language_model(
        "model.openai_compatible.chat_completions",
        model="diagnostic",
        client=client,
        structured_retries=retries,
    )
    metric = create_metric("metric.rag.answer_accuracy", llm=judge)
    client.chat_reply('{"rating":4}')
    for _ in range(5 * (retries + 1)):
        client.chat_reply(body, finish=finish)
    result = await Evaluator([metric]).arun(Dataset.from_records([ROW]))
    score = result.rows[0].metrics[metric.spec.id]
    assert score.status == "error"
    assert (score.error.category, score.error.code) == ("model_output_error", code)
    assert score.usage.generation.requests == len(client.calls) == 1 + attempts


@pytest.mark.parametrize(
    ("metric", "settings", "replies"),
    [
        (
            "factual_correctness",
            {"mode": "precision"},
            [
                {"claims": ["x"]},
                {"statements": [{"statement": "x", "reason": "judge", "verdict": -1}]},
            ],
        ),
        (
            "noise_sensitivity",
            {},
            [
                {"statements": ["gold"]},
                {"statements": ["x"]},
                {
                    "statements": [
                        {"statement": "gold", "reason": "judge", "verdict": 2}
                    ]
                },
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_invalid_verdict_stops_before_an_unrelated_transport_failure(
    client, metric, settings, replies
):
    plugin = create_metric("metric.rag." + metric, llm=model(client), **settings)
    for reply in replies:
        client.chat_reply(json.dumps(reply))
    client.responses.append(RuntimeError("an unnecessary request was made"))
    run = await Evaluator([plugin]).arun(Dataset.from_records([ROW]))
    score = run.rows[0].metrics[plugin.spec.id]
    assert (score.error.category, score.error.code) == (
        "model_output_error",
        "invalid_verdict",
    )
    assert score.usage.generation.requests == len(client.calls) == len(replies)


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "first"), FIRST_REPLIES)
async def test_failed_second_call_keeps_observed_usage(client, name, first):
    metric = create_metric("metric.rag." + name, llm=model(client))
    client.chat_reply(
        json.dumps(first), tokens=SimpleNamespace(prompt_tokens=7, completion_tokens=2)
    )
    client.responses.append(RuntimeError("offline transport failure"))
    run = await Evaluator([metric]).arun(Dataset.from_records([ROW]))
    score = run.rows[0].metrics[metric.spec.id]
    assert (score.status, score.error.category, score.error.exception_type) == (
        "error",
        "model_error",
        "RuntimeError",
    )
    usage = score.usage.generation
    assert len(client.calls) == usage.requests == 2
    assert usage.known_tokens == {"input_tokens": 7, "output_tokens": 2}
    assert usage.requests_without_usage == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "first", "settings"),
    [
        *((name, first, {}) for name, first in FIRST_REPLIES),
        (
            "context_precision_without_reference",
            {"verdict": 1, "reason": "late"},
            {"concurrency": 1},
        ),
    ],
)
async def test_direct_cancel_stops_following_requests_even_if_transport_swallows_it(
    client, name, first, settings
):
    metric = create_metric("metric.rag." + name, llm=model(client), **settings)
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def delayed():
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await release.wait()
        finished.set()
        return client.responses.popleft()

    client.responses.append(delayed)
    client.chat_reply(json.dumps(first))
    task = asyncio.create_task(
        metric.ascore(**{key: ROW[key] for key in metric.spec.inputs})
    )
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 2)
    assert len(client.calls) == 1


@pytest.mark.asyncio
async def test_cancelled_second_rating_preserves_the_first_judgment_usage(client):
    metric = create_metric("metric.rag.answer_accuracy", llm=model(client))
    client.chat_reply(
        '{"rating": 4}', tokens=SimpleNamespace(prompt_tokens=7, completion_tokens=2)
    )
    entered = asyncio.Event()

    async def blocked():
        entered.set()
        await asyncio.Future()

    client.responses.append(blocked)
    collector = RunCollector()
    run = asyncio.create_task(
        Evaluator([metric]).arun(Dataset.from_records([ROW]), collector=collector)
    )
    await asyncio.wait_for(entered.wait(), 2)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    partial = collector.snapshot()
    score = partial.rows[0].metrics[metric.spec.id]
    assert (partial.run_status, score.status) == ("cancelled", "cancelled")
    usage = score.usage.generation
    assert usage.requests == len(client.calls) == 2
    assert usage.known_tokens == {"input_tokens": 7, "output_tokens": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("passage_order", "reference_order", "expected"),
    [
        (["A", "A", "B"], ["A", "A", "B"], 1 / 3),
        (["B", "A", "A"], ["A", "B", "A"], 1 / 3),
        (["B", "B", "A"], ["A", "A", "B"], "verdict_statement_mismatch"),
        (["A", "B"], ["A", "A", "B"], "verdict_count_mismatch"),
    ],
)
async def test_noise_matches_verdicts_to_each_statement_occurrence(
    client, passage_order, reference_order, expected
):
    metric = create_metric("metric.rag.noise_sensitivity", llm=model(client))
    client.chat_reply('{"statements":["gold"]}')
    client.chat_reply('{"statements":["A","A","B"]}')

    def judgments(order, supported):
        return json.dumps(
            {
                "statements": [
                    {"statement": s, "reason": "test", "verdict": int(s == supported)}
                    for s in order
                ]
            }
        )

    client.chat_reply(judgments(["gold"], "gold"))
    client.chat_reply(judgments(passage_order, "B"))
    client.chat_reply(judgments(reference_order, "A"))
    run = await Evaluator([metric]).arun(
        Dataset.from_records([dict(ROW, retrieved_contexts=["passage"])])
    )
    score = run.rows[0].metrics[metric.spec.id]
    if isinstance(expected, str):
        assert score.status == "error" and score.error.code == expected
    else:
        assert (score.status, score.value) == ("success", expected)
    assert run.metrics[metric.spec.id]["revision"] == "2"


@pytest.mark.asyncio
async def test_noise_mode_and_model_partition_cache_and_bindings(client, tmp_path):
    cache = create_cache_backend(
        "cache.local.sqlite", namespace="noise", path=tmp_path / "cache.db"
    )
    data = Dataset.from_records([ROW])

    def bind(mode, deployment):
        metric = create_metric(
            "metric.rag.noise_sensitivity", llm=model(client, deployment), mode=mode
        )
        return MetricBinding(metric, key=mode)

    def queue_responses():
        client.chat_reply('{"statements":["gold"]}')
        client.chat_reply('{"statements":["A","B","C","D"]}')
        for flags in ([1], [1, 1, 1, 0], [0], [0, 0, 1, 1], [1, 0, 0, 0]):
            client.chat_reply(
                json.dumps(
                    {
                        "statements": [
                            {"statement": s, "reason": "fixture", "verdict": v}
                            for s, v in zip(
                                ["gold"] if len(flags) == 1 else "ABCD",
                                flags,
                                strict=True,
                            )
                        ]
                    }
                )
            )

    for deployment, mode, value in (
        ("judge", "relevant", 0.5),
        ("judge", "irrelevant", 0.25),
        ("other", "irrelevant", 0.25),
    ):
        queue_responses()
        cold = await Evaluator([bind(mode, deployment)], cache=cache).arun(data)
        score = cold.rows[0].metrics[mode]
        assert (score.status, score.value, score.cache_hit) == ("success", value, False)
        assert cold.usage.generation.requests == 7
        snapshot = cold.metrics[mode]["config_snapshot"]
        assert (
            snapshot["llm"]["config"]["model"] == deployment
            and snapshot["mode"] == mode
        )

    paired = [bind("relevant", "judge"), bind("irrelevant", "judge")]
    warm = await Evaluator(paired, cache=cache).arun(data)
    assert warm.usage is None and len(client.calls) == 21
    for key, value in (("relevant", 0.5), ("irrelevant", 0.25)):
        score = warm.rows[0].metrics[key]
        assert score.cache_hit and score.value == value
        assert warm.metrics[key]["direction"] == "lower_is_better"


@pytest.mark.parametrize(
    ("metric", "settings"),
    [
        ("factual_correctness", {"mode": "accuracy"}),
        ("factual_correctness", {"beta": float("nan")}),
        ("factual_correctness", {"atomicity": "medium"}),
        ("factual_correctness", {"coverage": "partial"}),
        ("noise_sensitivity", {"mode": "all"}),
    ],
)
def test_invalid_options_are_rejected_before_scoring(client, metric, settings):
    plugin_id = "metric.rag." + metric
    with pytest.raises(PluginError, match=plugin_id):
        registry.describe(plugin_id, **settings)
    with pytest.raises(PluginError, match=plugin_id):
        create_metric(plugin_id, llm=model(client), **settings)
    assert not client.calls
