from collections.abc import Iterable
from dataclasses import dataclass
from statistics import mean
from typing import Any

from tallyjudge.sdk.dataset import arguments_sha256, canonical_json, json_sha256
from tallyjudge.sdk.metrics import Control
from tallyjudge.sdk.results import (
    RowResult,
    RowTaskResult,
    RunResult,
    ScoreResult,
)
from tallyjudge.sdk.usage import ScoreUsage


@dataclass(frozen=True)
class ScoreComparison:
    left: ScoreResult | None
    right: ScoreResult | None
    changes: tuple[str, ...]
    delta: float | None


@dataclass(frozen=True)
class CaseComparison:
    case_id: str
    changes: tuple[str, ...]
    metrics: dict[str, ScoreComparison]
    left_task: RowTaskResult | None = None
    right_task: RowTaskResult | None = None


@dataclass(frozen=True)
class RunComparison:
    rows: list[CaseComparison]
    warnings: tuple[str, ...]


def _same(a: Any, b: Any) -> bool:
    return canonical_json(a) == canonical_json(b)


def _argument_hashes(
    row: RowResult,
    key: str,
    input_map: dict[str, str],
    original: dict[str, Any] | None,
) -> dict[str, str | None]:
    score = row.metrics[key]
    if score.input_sha256_by_name is not None:
        return score.input_sha256_by_name
    if score.inputs_sha256 is None:
        return {}
    source = original or {}
    output = row.task.output if row.task and row.task.output else {}
    # Historical runs without per-field hashes scored the output-first overlay.
    arguments = {
        name: output[column] if column in output else source[column]
        for name, column in input_map.items()
        if column in output or column in source
    }
    if arguments_sha256(arguments) != score.inputs_sha256:
        return {}
    return {
        name: json_sha256(value, sort_keys=False) for name, value in arguments.items()
    }


def _experiment_input_change(
    left: RunResult,
    right: RunResult,
    lrow: RowResult,
    rrow: RowResult,
    key: str,
    outputs: frozenset[str] | None,
    controls: Control | None,
) -> str | None:
    a, b = lrow.metrics[key], rrow.metrics[key]
    if a.inputs_sha256 is not None and b.inputs_sha256 is not None:
        if a.inputs_sha256 == b.inputs_sha256:
            return None
        if outputs is None:
            return "experiment_input_changed"
    input_map = left.metrics[key]["input_map"]
    bound = [
        name
        for name, column in input_map.items()
        if outputs is None
        or column not in outputs
        or (controls is not None and controls(name, column))
    ]
    if not bound:
        return None
    linput = left.inputs[lrow.input_index] if left.inputs is not None else None
    rinput = right.inputs[rrow.input_index] if right.inputs is not None else None
    before = _argument_hashes(
        lrow, key, input_map, linput if linput is not None else rinput
    )
    after = _argument_hashes(
        rrow, key, input_map, rinput if rinput is not None else linput
    )
    kind = "experiment_input" if outputs is None else "control_input"
    unknown = False
    for name in bound:
        lvalue, rvalue = before.get(name), after.get(name)
        if lvalue is None or rvalue is None:
            unknown = True
        elif lvalue != rvalue:
            return f"{kind}_changed"
    return f"{kind}_unverified" if unknown else None


def binding_differences(a: dict[str, Any], b: dict[str, Any]) -> tuple[str, ...]:
    """Name the scoring settings that make two metric bindings incomparable."""
    changes = [
        name
        for name in ("id", "revision", "config_snapshot", "input_map")
        if not _same(a[name], b[name])
    ]
    for name, default in (
        ("output_kind", "numeric"),
        ("direction", "higher_is_better"),
        ("labels", None),
        ("levels", None),
        ("ranking_length", None),
    ):
        if not _same(a.get(name, default), b.get(name, default)):
            changes.append(name)
    left_range, right_range = a.get("value_range"), b.get("value_range")
    if left_range is not None and right_range is not None and left_range != right_range:
        changes.append("value_range")
    return tuple(changes)


def compare_runs(left: RunResult, right: RunResult) -> RunComparison:
    """Compare right minus left for successful numeric scores with the same inputs and settings."""
    return _compare(left, right, None, None)


def _offline_controls_change(
    left: RunResult,
    right: RunResult,
    lrow: RowResult,
    rrow: RowResult,
    outputs: frozenset[str],
    controls: Control | None,
) -> tuple[str, ...]:
    if left.inputs is None or right.inputs is None:
        return ("control_input_unverified",)
    allowed = {
        col for col in outputs if not (controls is not None and controls(col, col))
    }
    raw_left = left.inputs[lrow.input_index]
    raw_right = right.inputs[rrow.input_index]
    linput = (
        {k: v for k, v in raw_left.items() if k not in allowed}
        if lrow.task is None
        else raw_left
    )
    rinput = (
        {k: v for k, v in raw_right.items() if k not in allowed}
        if rrow.task is None
        else raw_right
    )
    return () if _same(linput, rinput) else ("input_changed",)


def _compare(
    left: RunResult,
    right: RunResult,
    outputs: frozenset[str] | None,
    controls: Control | None,
) -> RunComparison:
    generated = any(
        entry["id_source"] == "generated"
        for run in (left, right)
        for entry in run.manifest
    )
    if generated and outputs is not None:
        raise ValueError("Paired experiments require provided case IDs")
    if generated and left.manifest != right.manifest:
        raise ValueError("Generated case IDs require identical ordered manifests")
    warnings = ("Sample IDs were generated from row positions",) if generated else ()
    sides = [
        {
            row.case_id: (row, item["sha256"])
            for row, item in zip(run.rows, run.manifest, strict=True)
        }
        for run in (left, right)
    ]
    before, after = sides
    keys = list(dict.fromkeys((*left.metrics, *right.metrics)))
    binding_changes = {}
    for key in keys:
        if key not in left.metrics or key not in right.metrics:
            binding_changes[key] = (
                "binding_missing_left"
                if key not in left.metrics
                else "binding_missing_right",
            )
            continue
        a, b = left.metrics[key], right.metrics[key]
        binding_changes[key] = binding_differences(a, b)
    rows = []
    for case_id in dict.fromkeys((*before, *after)):
        lrow, lhash = before.get(case_id, (None, None))
        rrow, rhash = after.get(case_id, (None, None))
        has_task = bool(lrow and rrow and (lrow.task or rrow.task))
        if lrow is None:
            changes = ("row_missing_left",)
        elif rrow is None:
            changes = ("row_missing_right",)
        elif lhash != rhash:
            if outputs is not None and (lrow.task is None or rrow.task is None):
                changes = _offline_controls_change(
                    left, right, lrow, rrow, outputs, controls
                )
            else:
                changes = ("input_changed",)
        else:
            changes = ()
        metrics = {}
        for key in keys:
            a = lrow.metrics.get(key) if lrow else None
            b = rrow.metrics.get(key) if rrow else None
            settings = binding_changes[key]
            if (
                not (changes or settings)
                and lrow
                and rrow
                and (has_task or outputs is not None)
            ):
                change = _experiment_input_change(
                    left, right, lrow, rrow, key, outputs, controls
                )
                if change is not None:
                    settings += (change,)
            elif (
                not (changes or settings)
                and a
                and b
                and a.inputs_sha256
                and b.inputs_sha256
                and a.inputs_sha256 != b.inputs_sha256
            ):
                settings += ("metric_input_changed",)
            delta = None
            if (
                not (changes or settings)
                and a
                and b
                and a.status == b.status == "success"
                and isinstance(a.value, float)
                and isinstance(b.value, float)
            ):
                delta = b.value - a.value
            metrics[key] = ScoreComparison(a, b, settings, delta)
        rows.append(
            CaseComparison(
                case_id,
                changes,
                metrics,
                lrow.task if lrow else None,
                rrow.task if rrow else None,
            )
        )
    return RunComparison(rows, warnings)


@dataclass(frozen=True)
class PairedScores:
    left_valid: int
    right_valid: int
    left_coverage: float | None
    right_coverage: float | None
    paired: int
    wins: int
    ties: int
    losses: int
    mean_delta: float | None


@dataclass(frozen=True)
class ExperimentComparison:
    rows: list[CaseComparison]
    metrics: dict[str, PairedScores]
    left_metadata: dict[str, Any] | None
    right_metadata: dict[str, Any] | None
    left_usage: ScoreUsage | None
    right_usage: ScoreUsage | None


def compare_experiments(
    left: RunResult,
    right: RunResult,
    *,
    output_fields: Iterable[str],
    controls: Control | None = None,
) -> ExperimentComparison:
    rows = _compare(left, right, frozenset(output_fields), controls).rows
    summaries = {}
    for key in dict.fromkeys((*left.metrics, *right.metrics)):
        left_valid = right_valid = paired = 0
        deltas = []
        for row in rows:
            scores = row.metrics[key]
            left_ok = scores.left is not None and scores.left.status == "success"
            right_ok = scores.right is not None and scores.right.status == "success"
            left_valid += left_ok
            right_valid += right_ok
            if left_ok and right_ok and not row.changes and not scores.changes:
                paired += 1
            if scores.delta is not None:
                deltas.append(scores.delta)
        sign = (
            -1 if left.metrics.get(key, {}).get("direction") == "lower_is_better" else 1
        )
        summaries[key] = PairedScores(
            left_valid,
            right_valid,
            left_valid / len(left.rows) if left.rows else None,
            right_valid / len(right.rows) if right.rows else None,
            paired,
            sum(sign * d > 0 for d in deltas),
            deltas.count(0),
            sum(sign * d < 0 for d in deltas),
            mean(deltas) if deltas else None,
        )
    return ExperimentComparison(
        rows, summaries, left.metadata, right.metadata, left.usage, right.usage
    )
