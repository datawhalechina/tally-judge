import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tallyjudge import (
    Evaluator,
    compare_experiments,
    compare_runs,
    create_analyzer,
    create_cache_backend,
    create_metric,
    create_storage_backend,
)
from tallyjudge._cli_format import (
    dump_json,
    experiment_comparison_dict,
    format_check_table,
    format_experiment_comparison_table,
    format_plugins_table,
    format_run_comparison_table,
    format_run_table,
    format_runs_list_table,
    plugin_entry,
    run_comparison_dict,
)
from tallyjudge.api._dataset import read_jsonl_dataset
from tallyjudge.api.comparison import APPLICATION_OUTPUT_FIELDS
from tallyjudge.api.suite import Suite
from tallyjudge.registry import registry
from tallyjudge.sdk.errors import PluginError
from tallyjudge.sdk.plugin import manifest_source
from tallyjudge.sdk.results import RunResult


def _parse_option(parser: argparse.ArgumentParser, text: str) -> tuple[str, Any]:
    if "=" not in text:
        parser.error(f"Expected KEY=VALUE for --option, got {text!r}")
    key, value = text.split("=", 1)
    if not key:
        parser.error(f"Option name cannot be empty in {text!r}")
    try:
        return key, json.loads(value)
    except ValueError:
        return key, value


def _parse_threshold(
    parser: argparse.ArgumentParser, flag: str, text: str
) -> tuple[str, float]:
    if "=" not in text:
        parser.error(f"Expected METRIC=NUMBER for {flag}, got {text!r}")
    key, raw = text.split("=", 1)
    if not key:
        parser.error(f"Metric key cannot be empty in {text!r}")
    try:
        limit = float(raw)
    except ValueError:
        parser.error(f"Invalid numeric threshold in {flag}: {raw!r}")
    if not math.isfinite(limit):
        parser.error(f"Threshold in {flag} must be finite, got {raw!r}")
    return key, limit


def _add_format_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=("json", "table"),
        default="json",
        help="Output format: structured JSON (default) or human-readable table.",
    )


def _list_saved_runs(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    entries: list[dict[str, Any]] = []
    files = sorted(
        root.glob("run-*.jsonl"),
        key=lambda item: (item.stat().st_mtime_ns, item.name),
    )
    for path in files:
        with path.open(encoding="utf-8") as stream:
            first_line = stream.readline()
        if not first_line.strip():
            continue
        try:
            header = json.loads(first_line)
            metadata = header.get("metadata")
            suite_info = metadata.get("suite") if isinstance(metadata, dict) else None
            suite_label = (
                f"{suite_info['id']}@{suite_info['revision']}"
                if isinstance(suite_info, dict)
                and "id" in suite_info
                and "revision" in suite_info
                else None
            )
            entries.append(
                {
                    "run_id": header["run_id"],
                    "run_status": header["run_status"],
                    "stop_reason": header["stop_reason"],
                    "row_count": header["row_count"],
                    "includes_inputs": header["includes_inputs"],
                    "suite": suite_label,
                    "metrics": list(header["metrics"]),
                }
            )
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid run file {path}: {exc}") from exc
    return entries


def _evaluate_gate(
    run: RunResult,
    *,
    min_coverage: float | None,
    min_means: Sequence[tuple[str, float]],
    max_means: Sequence[tuple[str, float]],
    max_errors: int | None,
) -> dict[str, Any]:
    problems: list[str] = []
    if run.run_status != "completed":
        problems.append(f"run_status={run.run_status} (stop_reason={run.stop_reason})")
    summary = run.summary
    for key, stats in summary.items():
        coverage = stats["coverage"]
        counts = stats["status_counts"]
        if min_coverage is not None and (coverage is None or coverage < min_coverage):
            problems.append(
                f"{key}: coverage {coverage} is below min_coverage {min_coverage}"
            )
        if max_errors is not None:
            errors = counts.get("error", 0) + counts.get("timeout", 0)
            if errors > max_errors:
                problems.append(
                    f"{key}: error+timeout count {errors} exceeds max_errors {max_errors}"
                )
    for key, limit in min_means:
        if key not in summary:
            problems.append(f"{key}: metric binding not found in run")
            continue
        mean = summary[key]["mean"]
        if mean is None or mean < limit:
            problems.append(f"{key}: mean {mean} is below min_mean {limit}")
    for key, limit in max_means:
        if key not in summary:
            problems.append(f"{key}: metric binding not found in run")
            continue
        mean = summary[key]["mean"]
        if mean is None or mean > limit:
            problems.append(f"{key}: mean {mean} exceeds max_mean {limit}")
    return {
        "run_id": run.run_id,
        "run_status": run.run_status,
        "passed": not problems,
        "problems": problems,
        "summary": summary,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tallyjudge",
        description="Evaluate RAG, Agent, Conversation, and Text2SQL applications.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    metrics = commands.add_parser(
        "metrics", help="Inspect registered evaluation metrics."
    ).add_subparsers(dest="action", required=True)
    metrics_list = metrics.add_parser(
        "list", help="List all registered metric IDs and their dependencies."
    )
    _add_format_arg(metrics_list)

    plugins = commands.add_parser(
        "plugins", help="Inspect all registered built-in and third-party plugins."
    ).add_subparsers(dest="action", required=True)
    plugins_list = plugins.add_parser(
        "list", help="List registered plugins, optionally filtered by kind."
    )
    plugins_list.add_argument(
        "--kind",
        help="Filter by plugin kind (e.g. metric, runner, importer, model, analyzer).",
    )
    _add_format_arg(plugins_list)

    manifest = commands.add_parser(
        "manifest",
        help="Generate plugin manifest Python source for an importable package.",
    )
    manifest.add_argument("package", help="Importable Python package name to scan.")

    run = commands.add_parser(
        "run",
        help="Score a JSONL dataset with parameterless metrics and save the run.",
    )
    run.add_argument(
        "--input",
        type=Path,
        required=True,
        help="UTF-8 JSONL dataset file (one sample JSON object per line).",
    )
    run.add_argument(
        "--metric",
        action="append",
        required=True,
        help="Metric plugin ID to run (may be specified multiple times).",
    )

    runs = commands.add_parser(
        "runs", help="List, inspect, compare, gate, and analyze saved runs."
    ).add_subparsers(dest="action", required=True)

    runs_list = runs.add_parser(
        "list", help="List saved runs in a local JSONL store directory."
    )
    runs_list.add_argument(
        "--store", type=Path, required=True, help="Run storage directory."
    )
    _add_format_arg(runs_list)

    show = runs.add_parser("show", help="Load and display a saved run by ID.")
    show.add_argument("run_id", help="Saved run identifier.")
    show.add_argument(
        "--store", type=Path, required=True, help="Run storage directory."
    )
    _add_format_arg(show)

    analyze = runs.add_parser(
        "analyze", help="Run an analyzer plugin across one or more saved runs."
    )
    analyze.add_argument(
        "run_id", nargs="+", help="One or more saved run IDs in order."
    )
    analyze.add_argument(
        "--store", type=Path, required=True, help="Run storage directory."
    )
    analyze.add_argument(
        "--analyzer", required=True, help="Analyzer plugin ID to execute."
    )
    analyze.add_argument(
        "--option",
        action="append",
        default=[],
        help="Analyzer constructor option as KEY=VALUE (JSON values are parsed).",
    )

    compare = runs.add_parser(
        "compare",
        help="Compare two saved runs (paired experiment diff or re-score diff).",
    )
    compare.add_argument("left_run_id", help="Baseline run ID.")
    compare.add_argument("right_run_id", help="Candidate run ID.")
    compare.add_argument(
        "--store", type=Path, required=True, help="Run storage directory."
    )
    compare.add_argument(
        "--mode",
        choices=("experiment", "run"),
        default="experiment",
        help="Comparison mode: 'experiment' (default) allows app outputs to differ; 'run' checks identical inputs.",
    )
    compare.add_argument(
        "--output-field",
        action="append",
        default=None,
        help="Allowed application output field in experiment mode (repeatable).",
    )
    compare.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any metric regresses or loses baseline paired coverage.",
    )
    _add_format_arg(compare)

    check = runs.add_parser(
        "check",
        help="Enforce CI quality gates (completion, coverage, mean, error limits) on a saved run.",
    )
    check.add_argument("run_id", help="Saved run identifier to check.")
    check.add_argument(
        "--store", type=Path, required=True, help="Run storage directory."
    )
    check.add_argument(
        "--min-coverage",
        type=float,
        default=None,
        help="Minimum required coverage ratio in [0.0, 1.0] for every metric.",
    )
    check.add_argument(
        "--min-mean",
        action="append",
        default=[],
        help="Minimum required mean as METRIC=NUMBER (repeatable).",
    )
    check.add_argument(
        "--max-mean",
        action="append",
        default=[],
        help="Maximum allowed mean as METRIC=NUMBER for lower-is-better metrics (repeatable).",
    )
    check.add_argument(
        "--max-errors",
        type=int,
        default=None,
        help="Maximum allowed error+timeout count per metric.",
    )
    _add_format_arg(check)

    suite = commands.add_parser(
        "suite", help="Preview or execute a TOML evaluation suite."
    ).add_subparsers(dest="action", required=True)
    suite_run = suite.add_parser(
        "run", help="Execute a TOML suite, save the run, and print results."
    )
    suite_show = suite.add_parser(
        "show", help="Display effective suite configuration after applying overlays."
    )

    for command in (run, suite_run):
        command.add_argument(
            "--store", type=Path, required=True, help="Run storage directory."
        )
        command.add_argument(
            "--cache",
            type=Path,
            default=None,
            help="Optional SQLite score cache file path to reuse completed scores.",
        )
        command.add_argument(
            "--no-inputs",
            dest="include_inputs",
            action="store_false",
            help=(
                "Omit original samples from the saved run. "
                "Task outputs, score reasons and details are still saved."
            ),
        )
        _add_format_arg(command)

    for command in (suite_run, suite_show):
        command.add_argument("file", type=Path, help="Primary suite TOML file.")
        command.add_argument(
            "--overlay",
            type=Path,
            action="append",
            default=[],
            help="Overlay TOML file layered in order (repeatable).",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "metrics":
            specs = registry.list(kind="metric")
            if args.format == "table":
                print(format_plugins_table(specs, include_kind=False))
            else:
                print(dump_json([plugin_entry(s, include_kind=False) for s in specs]))
            return 0

        if args.command == "plugins":
            specs = registry.list(kind=args.kind)
            if args.format == "table":
                print(format_plugins_table(specs, include_kind=True))
            else:
                print(dump_json([plugin_entry(s, include_kind=True) for s in specs]))
            return 0

        if args.command == "manifest":
            print(manifest_source(args.package), end="")
            return 0

        if args.command == "suite" and args.action == "show":
            print(dump_json(Suite.load(args.file, *args.overlay).effective_config()))
            return 0

        if args.command == "runs" and args.action == "list":
            entries = _list_saved_runs(args.store)
            if args.format == "table":
                print(format_runs_list_table(entries))
            else:
                print(dump_json(entries))
            return 0

        store = create_storage_backend("storage.local.jsonl", root=args.store)

        if args.command == "suite":
            cache = (
                create_cache_backend("cache.local.sqlite", path=args.cache)
                if args.cache is not None
                else None
            )
            result = Suite.load(args.file, *args.overlay).run(
                backend=store,
                include_inputs=args.include_inputs,
                cache=cache,
            )
            if args.format == "table":
                print(format_run_table(result))
            else:
                print(dump_json(result.to_dict(include_inputs=False)))
            return 0 if result.run_status == "completed" else 1

        if args.command == "runs" and args.action == "analyze":
            options = dict(_parse_option(parser, opt) for opt in args.option)
            try:
                analyzer = create_analyzer(args.analyzer, **options)
            except PluginError as exc:
                parser.error(str(exc))
            report = analyzer.analyze([store.load_run(run) for run in args.run_id])
            print(dump_json(report))
            return 0

        if args.command == "runs" and args.action == "compare":
            left = store.load_run(args.left_run_id)
            right = store.load_run(args.right_run_id)
            regressions: list[str] = []
            if args.mode == "experiment":
                fields = (
                    tuple(args.output_field)
                    if args.output_field is not None
                    else APPLICATION_OUTPUT_FIELDS
                )
                exp_report = compare_experiments(left, right, output_fields=fields)
                if args.format == "table":
                    print(format_experiment_comparison_table(left, right, exp_report))
                else:
                    print(
                        dump_json(experiment_comparison_dict(left, right, exp_report))
                    )
                if args.fail_on_regression:
                    for key, paired in exp_report.metrics.items():
                        if paired.losses > 0:
                            regressions.append(
                                f"{key}: {paired.losses} sample regression(s)"
                            )
                        if paired.paired < paired.left_valid:
                            regressions.append(
                                f"{key}: paired={paired.paired} < baseline valid={paired.left_valid}"
                            )
            else:
                run_report = compare_runs(left, right)
                if args.format == "table":
                    print(format_run_comparison_table(left, right, run_report))
                else:
                    print(dump_json(run_comparison_dict(left, right, run_report)))
                if args.fail_on_regression:
                    for row in run_report.rows:
                        if row.changes:
                            regressions.append(
                                f"{row.case_id}: {', '.join(row.changes)}"
                            )
                        for key, score in row.metrics.items():
                            if score.changes:
                                regressions.append(
                                    f"{row.case_id} {key}: {', '.join(score.changes)}"
                                )
                            elif score.delta is not None:
                                direction = left.metrics.get(key, {}).get(
                                    "direction", "higher_is_better"
                                )
                                lost = (
                                    score.delta > 0
                                    if direction == "lower_is_better"
                                    else score.delta < 0
                                )
                                if lost:
                                    regressions.append(
                                        f"{row.case_id} {key}: delta={score.delta:+.4f}"
                                    )
            for item in regressions:
                print(item, file=sys.stderr)
            return 1 if regressions else 0

        if args.command == "runs" and args.action == "check":
            if args.min_coverage is not None and not (0.0 <= args.min_coverage <= 1.0):
                parser.error("--min-coverage must be between 0.0 and 1.0")
            if args.max_errors is not None and args.max_errors < 0:
                parser.error("--max-errors must be >= 0")
            min_means = [
                _parse_threshold(parser, "--min-mean", item) for item in args.min_mean
            ]
            max_means = [
                _parse_threshold(parser, "--max-mean", item) for item in args.max_mean
            ]
            loaded = store.load_run(args.run_id)
            gate_report = _evaluate_gate(
                loaded,
                min_coverage=args.min_coverage,
                min_means=min_means,
                max_means=max_means,
                max_errors=args.max_errors,
            )
            if args.format == "table":
                print(format_check_table(gate_report))
            else:
                print(dump_json(gate_report))
            for problem in gate_report["problems"]:
                print(problem, file=sys.stderr)
            return 0 if gate_report["passed"] else 1

        if args.command == "runs":
            loaded = store.load_run(args.run_id)
            if args.format == "table":
                print(format_run_table(loaded, include_rows=True))
            else:
                print(dump_json(loaded.to_dict()))
            return 0

        try:
            cache = (
                create_cache_backend("cache.local.sqlite", path=args.cache)
                if args.cache is not None
                else None
            )
            evaluator = Evaluator(
                [create_metric(key) for key in args.metric],
                backend=store,
                include_inputs=args.include_inputs,
                cache=cache,
            )
        except (PluginError, ValueError) as exc:
            parser.error(str(exc))
        result = evaluator.run(read_jsonl_dataset(args.input))
        if args.format == "table":
            print(format_run_table(result))
        else:
            print(dump_json(result.to_dict(include_inputs=False)))
        return 0 if result.run_status == "completed" else 1
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
