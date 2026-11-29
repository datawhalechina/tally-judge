import asyncio
import json
from types import SimpleNamespace

import pytest

from tallyjudge import (
    Dataset,
    Evaluator,
    create_cache_backend,
    create_embedding_model,
    create_language_model,
    create_metric,
)
from tallyjudge.sdk.errors import InputValidationError, ModelOutputError
from tallyjudge.sdk.testing import ScriptedClient


@pytest.mark.asyncio
async def test_recall_requires_a_reference_and_maps_malformed_classifications(client):
    judge = make_judge(client)
    metric = create_metric("metric.rag.context_recall", llm=judge)
    data = Dataset.from_records(
        [{"user_input": "q", "retrieved_contexts": ["doc"], "reference": ""}]
    )
    invalid = (await Evaluator([metric]).arun(data)).rows[0].metrics[metric.spec.id]
    assert invalid.error.field == "reference" and not client.calls
    client.chat_reply('{"classifications":[{"reason":"missing attribution"}]}')
    data = Dataset.from_records(
        [{"user_input": "q", "retrieved_contexts": ["doc"], "reference": "answer"}]
    )
    failed = (await Evaluator([metric]).arun(data)).rows[0].metrics[metric.spec.id]
    assert (failed.status, failed.error.category, failed.error.code) == (
        "error",
        "model_output_error",
        "schema_validation",
    )
    assert failed.usage.generation.requests == 1


def make_judge(client, retries=0):
    return create_language_model(
        "model.openai_compatible.chat_completions",
        client=client,
        model="offline-judge",
        structured_retries=retries,
    )


@pytest.mark.asyncio
async def test_judges_on_different_endpoints_do_not_share_scores(tmp_path):
    cache = create_cache_backend(
        "cache.local.sqlite", path=tmp_path / "scores.db", namespace="same"
    )
    records = Dataset.from_records(
        [{"user_input": "q", "reference": "a", "retrieved_contexts": ["a"]}]
    )
    for host, verdict, hit in [
        ("first", 1, False),
        ("next", 0, False),
        ("next", 0, True),
    ]:
        client = ScriptedClient()
        client.base_url = f"https://{host}.invalid/v1"
        statement = {"statement": "a", "reason": "test", "attributed": verdict}
        client.chat_reply(json.dumps({"classifications": [statement]}))
        metric = create_metric("metric.rag.context_recall", llm=make_judge(client))
        result = await Evaluator([metric], cache=cache).arun(records)
        score = result.rows[0].metrics[metric.spec.id]
        assert (score.value, score.cache_hit, len(client.calls)) == (
            verdict,
            hit,
            int(not hit),
        )


@pytest.mark.parametrize(
    ("factory", "plugin"),
    [
        (create_language_model, "model.openai_compatible.chat_completions"),
        (create_embedding_model, "embedding.openai_compatible.embeddings"),
    ],
)
def test_client_identity_for_snapshots(factory, plugin):
    def snapshot(client, **config):
        return factory(plugin, client=client, model="same", **config).config_snapshot()

    first, second = ScriptedClient(), ScriptedClient()
    assert snapshot(first) != snapshot(second)
    assert snapshot(first, endpoint_id="tenant") == snapshot(
        second, endpoint_id="tenant"
    )
    first.base_url = "https://sample.invalid/secret-path?key=sensitive"
    second.base_url = "https://other.invalid/v1"
    recorded = snapshot(first)
    assert recorded != snapshot(second)
    assert all(
        part not in str(recorded)
        for part in ("sample.invalid", "secret-path", "sensitive")
    )


@pytest.mark.parametrize("invalid", [2, -1])
@pytest.mark.parametrize(
    "name,answer_field",
    [
        ("context_precision_with_reference", "reference"),
        ("context_precision_without_reference", "response"),
        ("context_recall", "reference"),
    ],
)
@pytest.mark.asyncio
async def test_nonbinary_verdict_fails_before_it_can_be_averaged(
    client, name, answer_field, invalid
):
    metric = create_metric("metric.rag." + name, llm=make_judge(client))
    inputs = {"user_input": "q", answer_field: "answer", "retrieved_contexts": ["a"]}
    if name == "context_recall":
        payload = {
            "classifications": [
                {"statement": "a", "reason": "test", "attributed": invalid},
                {"statement": "b", "reason": "test", "attributed": 0},
            ]
        }
    else:
        payload = {"verdict": invalid, "reason": "test"}
    client.chat_reply(json.dumps(payload))
    run = await Evaluator([metric]).arun(Dataset.from_records([inputs]))
    score = run.rows[0].metrics[metric.spec.id]
    assert (score.status, score.value) == ("error", None)
    assert (score.error.category, score.error.code) == (
        "model_output_error",
        "invalid_verdict",
    )
    assert score.usage.generation.requests == 1
    assert run.summary[metric.spec.id]["valid_count"] == 0
    assert (
        metric.spec.revision == "2"
        and metric.config_snapshot()["prompt_revision"] == "1"
    )

    client.chat_reply(json.dumps(payload))
    with pytest.raises(ModelOutputError) as caught:
        await metric.ascore_inputs(inputs)
    assert caught.value.code == "invalid_verdict"


@pytest.mark.parametrize("without_reference", [True, False])
@pytest.mark.asyncio
async def test_precision_rejects_empty_answer_before_any_call(
    client, without_reference
):
    suffix = "without_reference" if without_reference else "with_reference"
    metric = create_metric(
        "metric.rag.context_precision_" + suffix, llm=make_judge(client)
    )
    with pytest.raises(InputValidationError):
        await metric.ascore_inputs(
            {
                "user_input": "question",
                "response" if without_reference else "reference": "",
                "retrieved_contexts": ["evidence"],
            }
        )
    assert client.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["with_reference", "without_reference"])
async def test_precision_accepts_positional_question_answer_and_passages(
    client, suffix
):
    metric = create_metric(
        "metric.rag.context_precision_" + suffix, llm=make_judge(client)
    )
    for verdict in (1, 0, 1):
        client.chat_reply(json.dumps({"verdict": verdict, "reason": "test"}))
    score = await metric.ascore("question", "answer", ["first", "second", "third"])
    assert score.value == pytest.approx(5 / 6)
    assert len(client.calls) == 3


@pytest.mark.asyncio
async def test_failed_later_passage_keeps_usage_from_earlier_attempts(client):
    metric = create_metric(
        "metric.rag.context_precision_with_reference",
        llm=make_judge(client, retries=1),
        concurrency=1,
    )
    client.chat_reply("not JSON")
    client.chat_reply(
        json.dumps({"verdict": 1, "reason": "match"}),
        tokens=SimpleNamespace(prompt_tokens=4, completion_tokens=2),
    )
    client.responses.append(RuntimeError("transport failed"))
    result = await Evaluator([metric]).arun(
        Dataset.from_records(
            [
                {
                    "user_input": "q",
                    "reference": "r",
                    "retrieved_contexts": ["a", "b", "c"],
                }
            ]
        )
    )
    score = result.rows[0].metrics[metric.spec.id]
    assert (score.status, score.error.category) == ("error", "model_error")
    assert len(client.calls) == score.usage.generation.requests == 3
    assert score.usage.generation.known_tokens == {
        "input_tokens": 4,
        "output_tokens": 2,
    }
    assert score.usage.generation.requests_without_usage == 2


@pytest.mark.asyncio
async def test_passages_are_judged_concurrently_but_ranked_in_retrieval_order(client):
    waiting, release = [], asyncio.Event()

    def reply(verdict):
        async def respond():
            waiting.append(verdict)
            await release.wait()
            return SimpleNamespace(
                model="served-chat",
                usage=None,
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps({"verdict": verdict, "reason": "r"}),
                            refusal=None,
                        ),
                        finish_reason="stop",
                    )
                ],
            )

        return respond

    client.responses.extend(reply(verdict) for verdict in (0, 1, 1))
    metric = create_metric(
        "metric.rag.context_precision_with_reference",
        llm=make_judge(client),
        concurrency=2,
    )
    task = asyncio.create_task(
        metric.ascore_inputs(
            {"user_input": "q", "reference": "r", "retrieved_contexts": ["a", "b", "c"]}
        )
    )
    await asyncio.sleep(0.05)
    assert waiting == [0, 1]
    release.set()
    assert (await task).value == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert len(client.calls) == 3
