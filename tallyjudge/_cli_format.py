"""Formatting and serialization helpers for the TallyJudge command-line interface."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from tallyjudge.sdk.comparison import (
    CaseComparison,
    ExperimentComparison,
    RunComparison,
)
from tallyjudge.sdk.plugin import PluginSpec
from tallyjudge.sdk.results import RunResult


def dump_json(payload: Any) -> str:
    """Serialize CLI output as readable, UTF-8 multi-line JSON."""
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render an aligned plain-text table without external dependencies."""
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    fmt = "  ".join(f"{{:<{width}}}" for width in widths)
    divider = "  ".join("-" * width for width in widths)
    lines = [fmt.format(*headers), divider]
    lines.extend(fmt.format(*row) for row in rows)
    return "\n".join(lines)


def _fmt_num(value: float | None, *, pct: bool = False, signed: bool = False) -> str:
    if value is None:
        return "-"
    if pct:
        return f"{value:.1%}"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _fmt_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def plugin_entry(spec: PluginSpec, *, include_kind: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    if include_kind:
        entry["kind"] = spec.kind
    entry["id"] = spec.id
    entry["dependencies"] = dict(spec.dependencies)
    if spec.optional_dependencies:
        entry["optional_dependencies"] = dict(spec.optional_dependencies)
    if include_kind and spec.install_extra:
        entry["install_extra"] = spec.install_extra
    if include_kind and spec.produces:
        entry["produces"] = spec.produces
    return entry


def format_plugins_table(specs: Sequence[PluginSpec], *, include_kind: bool) -> str:
    if include_kind:
        headers = ("KIND", "PLUGIN ID", "DEPENDENCIES", "EXTRA")
        rows = [
            (
                spec.kind,
                spec.id,
                ", ".join(
                    [
                        *(f"{k}:{v}" for k, v in spec.dependencies.items()),
                        *(f"{k}:{v}?" for k, v in spec.optional_dependencies.items()),
                    ]
                )
                or "-",
                spec.install_extra or "-",
            )
            for spec in specs
        ]
    else:
        headers = ("METRIC ID", "DEPENDENCIES", "EXTRA")
        rows = [
            (
                spec.id,
                ", ".join(
                    [
                        *(f"{k}:{v}" for k, v in spec.dependencies.items()),
                        *(f"{k}:{v}?" for k, v in spec.optional_dependencies.items()),
                    ]
                )
                or "-",
                spec.install_extra or "-",
            )
            for spec in specs
        ]
    return render_table(headers, rows)


def format_run_table(result: RunResult, *, include_rows: bool = False) -> str:
    header = f"run_id: {result.run_id}  status: {result.run_status}"
    if result.stop_reason:
        header += f" ({result.stop_reason})"
    if result.metadata and "suite" in result.metadata:
        suite = result.metadata["suite"]
        header += f"  suite: {suite.get('id')}@{suite.get('revision')}"

    summary = result.summary
    metric_rows = []
    for key, stats in summary.items():
        counts = stats["status_counts"]
        errors = counts.get("error", 0) + counts.get("timeout", 0)
        undef = counts.get("undefined", 0)
        detail = _fmt_num(stats["mean"])
        if "label_counts" in stats:
            detail = ", ".join(f"{k}={v}" for k, v in stats["label_counts"].items())
        metric_rows.append(
            (
                key,
                f"{stats['valid_count']}/{stats['total']}",
                _fmt_num(stats["coverage"], pct=True),
                detail,
                str(undef),
                str(errors),
            )
        )
    parts = [
        header,
        "",
        render_table(
            ("METRIC", "VALID", "COVERAGE", "MEAN / LABELS", "UNDEFINED", "ERRORS"),
            metric_rows,
        ),
    ]
    if include_rows and result.rows:
        case_rows = []
        for row in result.rows:
            task_status = row.task.status if row.task is not None else "-"
            for key, score in row.metrics.items():
                note = score.error.code or score.error.category if score.error else ""
                case_rows.append(
                    (
                        row.case_id,
                        task_status,
                        key,
                        score.status,
                        _fmt_value(score.value),
                        note,
                    )
                )
        parts.extend(
            [
                "",
                render_table(
                    ("CASE ID", "TASK", "METRIC", "STATUS", "VALUE", "ERROR / CODE"),
                    case_rows,
                ),
            ]
        )
    return "\n".join(parts)


def format_runs_list_table(entries: Sequence[dict[str, Any]]) -> str:
    rows = [
        (
            entry["run_id"],
            entry["run_status"],
            str(entry["row_count"]),
            "yes" if entry["includes_inputs"] else "no",
            entry.get("suite") or "-",
            ", ".join(entry["metrics"]),
        )
        for entry in entries
    ]
    return render_table(
        ("RUN ID", "STATUS", "ROWS", "INPUTS", "SUITE", "METRICS"), rows
    )


def _serialize_case_comparison(row: CaseComparison) -> dict[str, Any]:
    return {
        "case_id": row.case_id,
        "changes": list(row.changes),
        "metrics": {
            key: {
                "left_status": item.left.status if item.left else None,
                "left_value": item.left.value if item.left else None,
                "right_status": item.right.status if item.right else None,
                "right_value": item.right.value if item.right else None,
                "delta": item.delta,
                "changes": list(item.changes),
            }
            for key, item in row.metrics.items()
        },
    }


def experiment_comparison_dict(
    left: RunResult, right: RunResult, report: ExperimentComparison
) -> dict[str, Any]:
    return {
        "mode": "experiment",
        "left_run_id": left.run_id,
        "right_run_id": right.run_id,
        "left_metadata": report.left_metadata,
        "right_metadata": report.right_metadata,
        "left_usage": asdict(report.left_usage) if report.left_usage else None,
        "right_usage": asdict(report.right_usage) if report.right_usage else None,
        "metrics": {key: asdict(paired) for key, paired in report.metrics.items()},
        "rows": [_serialize_case_comparison(row) for row in report.rows],
    }


def run_comparison_dict(
    left: RunResult, right: RunResult, report: RunComparison
) -> dict[str, Any]:
    return {
        "mode": "run",
        "left_run_id": left.run_id,
        "right_run_id": right.run_id,
        "warnings": list(report.warnings),
        "rows": [_serialize_case_comparison(row) for row in report.rows],
    }


def format_experiment_comparison_table(
    left: RunResult, right: RunResult, report: ExperimentComparison
) -> str:
    header = f"compare (experiment): {left.run_id} -> {right.run_id}"
    summary_rows = [
        (
            key,
            f"{p.paired} ({p.left_valid}->{p.right_valid})",
            f"{_fmt_num(p.left_coverage, pct=True)} -> {_fmt_num(p.right_coverage, pct=True)}",
            str(p.wins),
            str(p.ties),
            str(p.losses),
            _fmt_num(p.mean_delta, signed=True),
        )
        for key, p in report.metrics.items()
    ]
    parts = [
        header,
        "",
        render_table(
            ("METRIC", "PAIRED", "COVERAGE", "WINS", "TIES", "LOSSES", "MEAN DELTA"),
            summary_rows,
        ),
    ]
    changed_rows = []
    for row in report.rows:
        for key, score in row.metrics.items():
            notes = [*row.changes, *score.changes]
            if notes or (score.delta is not None and score.delta != 0):
                changed_rows.append(
                    (
                        row.case_id,
                        key,
                        _fmt_value(score.left.value if score.left else None),
                        _fmt_value(score.right.value if score.right else None),
                        _fmt_num(score.delta, signed=True),
                        ", ".join(notes) or "-",
                    )
                )
    if changed_rows:
        parts.extend(
            [
                "",
                render_table(
                    ("CASE ID", "METRIC", "LEFT", "RIGHT", "DELTA", "CHANGES"),
                    changed_rows,
                ),
            ]
        )
    return "\n".join(parts)


def format_run_comparison_table(
    left: RunResult, right: RunResult, report: RunComparison
) -> str:
    header = f"compare (run): {left.run_id} -> {right.run_id}"
    rows = []
    for row in report.rows:
        for key, score in row.metrics.items():
            notes = [*row.changes, *score.changes]
            rows.append(
                (
                    row.case_id,
                    key,
                    _fmt_value(score.left.value if score.left else None),
                    _fmt_value(score.right.value if score.right else None),
                    _fmt_num(score.delta, signed=True),
                    ", ".join(notes) or "-",
                )
            )
    parts = [header]
    if report.warnings:
        parts.append("warnings: " + "; ".join(report.warnings))
    parts.extend(
        [
            "",
            render_table(
                ("CASE ID", "METRIC", "LEFT", "RIGHT", "DELTA", "CHANGES"), rows
            ),
        ]
    )
    return "\n".join(parts)


def format_check_table(report: dict[str, Any]) -> str:
    verdict = "PASSED" if report["passed"] else "FAILED"
    lines = [
        f"run_id: {report['run_id']}  status: {report['run_status']}  gate: {verdict}"
    ]
    if report["problems"]:
        lines.append("")
        lines.extend(f"- {item}" for item in report["problems"])
    return "\n".join(lines)
