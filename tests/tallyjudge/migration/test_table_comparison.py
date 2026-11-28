"""DataCompyScore collections baselines from Ragas ec00339, DataCompy 0.19.5."""

import pytest

from tallyjudge import Dataset, Evaluator, MetricBinding, create_metric
from tallyjudge.sdk.errors import PluginError

pytest.importorskip("datacompy")

TABLE = "metric.data.table_comparison"


@pytest.mark.parametrize(
    "mode,reference,response,precision,recall",
    [
        ("rows", "id,name\n1,A\n2,B", "id,name\n1,A\n2,B\n3,C", 2 / 3, 1.0),
        ("rows", "id\n1\n2", "id\n2\n1", 0.0, 0.0),
        ("rows", "ID,value\n1,10.0\n2,NA", "id,VALUE\n1,10\n2,", 1.0, 1.0),
        ("rows", "id,name", "id,name", 0.0, 0.0),
        ("rows", "id,name", "id,name\n1,A", 0.0, 0.0),
        # DataCompy evaluates only shared columns when counting matching rows.
        ("rows", "a\n1\n2", "b\n3\n4", 1.0, 1.0),
        ("columns", "a\n1\n2", "b\n3\n4", 0.0, 0.0),
        ("columns", "id,name", "id,name", 1.0, 1.0),
        ("columns", "id\n1", "id\n1\n2", 1.0, 1.0),
        (
            "columns",
            "id,name,age\n1,A,10\n2,B,20",
            "name,id,age,flag\nA,1,18,t\nB,2,20,f",
            0.5,
            2 / 3,
        ),
    ],
)
def test_archive_scores_and_reason(mode, reference, response, precision, recall):
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    expected = {"precision": precision, "recall": recall, "f1": f1}
    bindings = [
        MetricBinding(create_metric(TABLE, mode=mode, metric=name), key=name)
        for name in expected
    ]
    scores = (
        Evaluator(bindings)
        .run(Dataset.from_records([{"reference": reference, "response": response}]))
        .rows[0]
        .metrics
    )
    for name, score in scores.items():
        assert score.status == "success"
        assert score.value == pytest.approx(expected[name])
        assert score.reason == (
            f"Mode: {mode}, Precision: {precision:.4f}, Recall: {recall:.4f}"
        )


def test_default_score_and_invalid_csv_are_distinct_from_type_errors():
    metric = create_metric(TABLE)
    assert metric.config_snapshot() == {"mode": "rows", "metric": "f1"}
    result = Evaluator([metric]).run(
        Dataset.from_records(
            [
                {"reference": "id\n1\n2", "response": "id\n1\n2\n3"},
                {"reference": "", "response": "id\n1"},
                {"reference": "id\n1", "response": '"unfinished'},
                {"reference": "id\n1", "response": 17},
            ]
        )
    )
    good, empty, malformed, nontext = [row.metrics[TABLE] for row in result.rows]
    assert good.value == pytest.approx(0.8)
    for score in (empty, malformed):
        assert (score.status, score.value, score.error.code) == (
            "undefined",
            None,
            "invalid_csv",
        )
    assert (nontext.status, nontext.error.field) == ("error", "response")


@pytest.mark.parametrize("config", [{"mode": "cells"}, {"metric": "accuracy"}])
def test_reject_unknown_settings(config):
    with pytest.raises(PluginError):
        create_metric(TABLE, **config)
