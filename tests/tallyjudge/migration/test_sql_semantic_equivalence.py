"""Model-boundary replays of SQLSemanticEquivalence from Ragas ec00339."""

import hashlib
import json
from types import SimpleNamespace

import pydantic
import pytest

from tallyjudge import Dataset, Evaluator, create_language_model, create_metric

SQL = {
    "response": " SELECT COUNT(total) FROM orders; ",
    "reference": "SELECT COUNT(*) FROM orders;",
}
# Digests of SQLEquivalencePrompt.to_string with Pydantic 2.14.3 and
# with the embedded JSON schema keys sorted for other supported releases.
ARCHIVED = {
    "empty": (
        "ae38b2e9475b1eaa2639baddb136ed8079950792f7b972006a6e4b803b73bc45",
        "d97b18e876674dd2bff8aec87872406595bfd83b815386c6284d966af8a1984d",
    ),
    "with_schema": (
        "b226dd9c7bb76b1b0e76c60b47e114221c9307b62d72286b64dd7e4f3a5b8b26",
        "b63ef34ca1836998b188550c2340dec747b9f2b6ad1de000e2cdcdd0e34463b2",
    ),
}


@pytest.fixture
def metric(client):
    judge = create_language_model(
        "model.openai_compatible.chat_completions",
        client=client,
        model="offline",
        structured_retries=0,
    )
    return create_metric("metric.sql.semantic_equivalence", llm=judge)


@pytest.mark.parametrize(
    "schema,baseline,verdict",
    [
        ({}, "empty", False),
        ({"reference_contexts": None}, "empty", False),
        ({"reference_contexts": []}, "empty", False),
        (
            {"reference_contexts": ["orders(id, total)", "returns(order_id)"]},
            "with_schema",
            True,
        ),
    ],
)
def test_archived_sql_prompt_score_and_reason(
    client, metric, schema, baseline, verdict
):
    client.chat_reply(
        json.dumps(
            {
                "equivalent": verdict,
                "response_explanation": "Counts non-null totals.",
                "reference_explanation": "Counts rows.",
            }
        ),
        tokens=SimpleNamespace(prompt_tokens=12, completion_tokens=8),
    )
    row = Evaluator([metric]).run(Dataset.from_records([SQL | schema])).rows[0]
    score = row.metrics[metric.spec.id]
    assert (score.status, score.value, score.reason) == (
        "success",
        float(verdict),
        "Response: Counts non-null totals.\nReference: Counts rows.",
    )
    assert score.usage.generation.requests == 1
    assert score.usage.generation.known_tokens == {
        "input_tokens": 12,
        "output_tokens": 8,
    }
    [(_, request)] = client.calls
    [message] = request["messages"]
    assert message["role"] == "user"
    prompt = message["content"]
    raw, normalized = ARCHIVED[baseline]
    if pydantic.__version__ == "2.14.3":
        assert hashlib.sha256(prompt.encode()).hexdigest() == raw
    prefix, rest = prompt.split("as specified in JSON Schema:\n", 1)
    schema_text, suffix = rest.split("Do not use single quotes", 1)
    canonical = json.dumps(
        [prefix, json.loads(schema_text), suffix],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    assert hashlib.sha256(canonical.encode()).hexdigest() == normalized


@pytest.mark.parametrize(
    "field,value",
    [("reference", ""), ("response", " \t"), ("reference_contexts", "orders(id)")],
)
def test_invalid_sql_input_does_not_call_the_judge(client, metric, field, value):
    row = Evaluator([metric]).run(Dataset.from_records([SQL | {field: value}])).rows[0]
    score = row.metrics[metric.spec.id]
    assert (score.status, score.error.category, score.error.field) == (
        "error",
        "validation_error",
        field,
    )
    assert client.calls == []


def test_invalid_sql_judgment_is_an_error(client, metric):
    client.chat_reply('{"equivalent":true}')
    row = Evaluator([metric]).run(Dataset.from_records([SQL])).rows[0]
    score = row.metrics[metric.spec.id]
    assert (score.status, score.error.code) == ("error", "schema_validation")
