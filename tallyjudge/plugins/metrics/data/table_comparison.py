"""TableComparisonMetric, from Ragas DataCompyScore (ec00339, Apache-2.0).

Preserves DataCompy's index alignment and the collections metric's zero scores
for empty row denominators. Unreadable CSV has an undefined score instead of NaN.
"""

import asyncio
from importlib import import_module
from io import StringIO
from typing import Literal

from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.errors import UndefinedScore
from tallyjudge.sdk.metrics import MetricBase, MetricSpec
from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.results import MetricResult

type Mode = Literal["rows", "columns"]
type Measure = Literal["precision", "recall", "f1"]


class TableComparisonConfig(EmptyConfig):
    mode: Mode = "rows"
    metric: Measure = "f1"


class TableComparisonMetric(MetricBase):
    """Score matching rows or columns of two CSV query results."""

    plugin = Plugin(
        "metric", requires=("datacompy", "pandas"), extra="table-comparison"
    )
    Config = TableComparisonConfig
    spec = MetricSpec(
        "metric.data.table_comparison",
        "1",
        {"reference": str, "response": str},
        value_range=(0.0, 1.0),
    )

    def __init__(self, *, mode: Mode = "rows", metric: Measure = "f1"):
        self.config = self.Config(mode=mode, metric=metric)
        self._pandas = import_module("pandas")
        self._compare = import_module("datacompy.core").Compare

    def config_snapshot(self) -> dict[str, str]:
        """Identify the compared axis and the reported measure in saved results."""
        return self.config.model_dump()

    async def ascore(self, reference: str, response: str) -> MetricResult:
        """Compare the candidate and reference CSV without blocking other scores."""
        return await asyncio.to_thread(self._score_tables, reference, response)

    def _score_tables(self, reference: str, response: str) -> MetricResult:
        try:
            expected = self._pandas.read_csv(StringIO(reference))
            actual = self._pandas.read_csv(StringIO(response))
        except ValueError as exc:
            raise UndefinedScore("invalid_csv") from exc

        comparison = self._compare(expected, actual, on_index=True)
        if self.config.mode == "rows":
            matches = comparison.count_matching_rows()
            expected_count, actual_count = len(expected), len(actual)
        else:
            matches = sum(stat["unequal_cnt"] == 0 for stat in comparison.column_stats)
            expected_count, actual_count = len(expected.columns), len(actual.columns)

        precision = matches / actual_count if actual_count else 0.0
        recall = matches / expected_count if expected_count else 0.0
        if self.config.metric == "precision":
            score = precision
        elif self.config.metric == "recall":
            score = recall
        else:
            score = 2 * (precision * recall) / (precision + recall) if matches else 0.0
        return MetricResult(
            float(score),
            f"Mode: {self.config.mode}, Precision: {precision:.4f}, Recall: {recall:.4f}",
        )
