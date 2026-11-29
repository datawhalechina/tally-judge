from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tallyjudge.sdk.dataset import canonical_json
from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.results import RowResult, RunResult, aggregate


class ByFieldConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    field: str = Field(min_length=1)


class ByFieldAnalyzer:
    plugin = Plugin("analyzer")
    plugin_id = "analyzer.summary.by_field"
    Config = ByFieldConfig

    def __init__(self, *, field: str):
        self.field = ByFieldConfig(field=field).field

    def _groups(self, run: RunResult) -> dict[str, Any]:
        if run.inputs is None:
            raise ValueError(f"Run {run.run_id} was saved without its inputs")
        groups: dict[str, tuple[type, list[RowResult]]] = {}
        for row in run.rows:
            value = run.inputs[row.input_index].get(self.field)
            name = value if isinstance(value, str) else canonical_json(value)
            label_type, rows = groups.setdefault(name, (type(value), []))
            if label_type is not type(value):
                raise ValueError(
                    f"Ambiguous group label {name!r} for field {self.field!r}: "
                    f"both {label_type.__name__} and {type(value).__name__} values use it"
                )
            rows.append(row)
        return {
            name: aggregate(rows, run.metrics) for name, (_, rows) in groups.items()
        }

    def analyze(self, runs: Sequence[RunResult]) -> dict[str, Any]:
        """Summarize each group, rejecting field values with ambiguous report labels."""
        return {
            "field": self.field,
            "runs": [
                {"run_id": run.run_id, "groups": self._groups(run)} for run in runs
            ],
        }
