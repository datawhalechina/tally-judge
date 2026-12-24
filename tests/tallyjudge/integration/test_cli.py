import json
import subprocess
import sys

import pytest

from tallyjudge import Dataset, Evaluator, create_metric, create_storage_backend
from tallyjudge.cli import main

EXACT = "metric.text.exact_match"


def test_cli_and_python_agree_across_processes(tmp_path):
    data = [
        {"case_id": "z", "response": "ok", "reference": "ok"},
        {"case_id": "a", "response": 5, "reference": "ok"},
    ]
    path = tmp_path / "input.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in data), encoding="utf-8")

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "tallyjudge.cli", *map(str, args)],
            capture_output=True,
            text=True,
            check=True,
        )

    metrics = json.loads(cli("metrics", "list").stdout)
    assert EXACT in [m["id"] for m in metrics]
    saved = json.loads(
        cli("run", "--input", path, "--metric", EXACT, "--store", tmp_path).stdout
    )
    shown = json.loads(cli("runs", "show", saved["run_id"], "--store", tmp_path).stdout)
    expected = Evaluator([create_metric(EXACT)]).run(Dataset.from_records(data))
    assert shown["rows"] == saved["rows"] == expected.to_dict()["rows"]
    assert shown["summary"] == expected.summary and shown["inputs"] == data
    assert (
        create_storage_backend("storage.local.jsonl", root=tmp_path)
        .load_run(saved["run_id"])
        .rows
        == expected.rows
    )


@pytest.fixture(params=["run", "suite run"])
def jsonl_command(request, tmp_path):
    samples = tmp_path / "samples.jsonl"
    if request.param == "run":
        args = ["run", "--input", str(samples), "--metric", EXACT]
        id_field = "case_id"
    else:
        suite = tmp_path / "suite.toml"
        suite.write_text(
            'id = "check"\nrevision = "1"\n'
            '[dataset]\npath = "samples.jsonl"\nid_field = "sample_id"\n'
            f'[metrics.exact]\nplugin = "{EXACT}"\n',
            encoding="utf-8",
        )
        args = ["suite", "run", str(suite)]
        id_field = "sample_id"
    return [*args, "--store", str(tmp_path)], samples, id_field


def test_run_commands_skip_blank_lines_and_omit_saved_inputs(
    jsonl_command, tmp_path, capsys
):
    args, samples, id_field = jsonl_command
    rows = [{id_field: key, "response": "a", "reference": "a"} for key in ("x", "y")]
    samples.write_text("\n \t\n".join(map(json.dumps, rows)) + "\n\n", encoding="utf-8")

    assert main([*args, "--no-inputs"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert "inputs" not in printed
    assert main(["runs", "show", printed["run_id"], "--store", str(tmp_path)]) == 0
    stored = json.loads(capsys.readouterr().out)
    assert "inputs" not in stored
    assert [row["case_id"] for row in stored["rows"]] == ["x", "y"]
    assert stored["rows"] == printed["rows"]


def test_run_commands_reject_invalid_json_on_nonblank_lines(jsonl_command, capsys):
    args, samples, _ = jsonl_command
    samples.write_text('{}\n  \n{"broken":\n', encoding="utf-8")
    assert main(args) == 1
    assert "Expecting value" in capsys.readouterr().err


def test_cli_exit_codes(tmp_path, monkeypatch):
    args = [
        "run",
        "--input",
        str(tmp_path / "missing"),
        "--store",
        str(tmp_path),
        "--metric",
    ]
    assert main([*args, EXACT]) == 1
    with pytest.raises(SystemExit) as error:
        main([*args, "metric.rag.faithfulness"])
    assert error.value.code == 2
    path = tmp_path / "missing"
    path.write_text("{}\n", encoding="utf-8")

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(Evaluator, "run", interrupt)
    assert main([*args, EXACT]) == 130


def test_cli_plugins_runs_list_compare_check_and_table_formats(tmp_path, capsys):
    base_data = [
        {"case_id": "c1", "response": "周一", "reference": "周一"},
        {"case_id": "c2", "response": "14天", "reference": "14天"},
    ]
    cand_data = [
        {"case_id": "c1", "response": "周一", "reference": "周一"},
        {"case_id": "c2", "response": "7天", "reference": "14天"},
    ]
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"
    base_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in base_data),
        encoding="utf-8",
    )
    cand_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cand_data),
        encoding="utf-8",
    )
    store_dir = tmp_path / "runs"
    cache_path = tmp_path / "scores.sqlite"

    # plugins list (JSON and table, filtered by kind)
    assert main(["plugins", "list", "--kind", "importer"]) == 0
    importers = json.loads(capsys.readouterr().out)
    assert any(item["id"] == "importer.dify.trace" for item in importers)
    assert all(item["kind"] == "importer" for item in importers)

    assert main(["plugins", "list", "--kind", "runner", "--format", "table"]) == 0
    table_out = capsys.readouterr().out
    assert "PLUGIN ID" in table_out and "runner.http.json" in table_out

    assert main(["metrics", "list", "--format", "table"]) == 0
    assert EXACT in capsys.readouterr().out

    # Empty runs list before any run is saved
    assert main(["runs", "list", "--store", str(store_dir)]) == 0
    assert json.loads(capsys.readouterr().out) == []

    # Run baseline and candidate (with SQLite cache option)
    assert (
        main(
            [
                "run",
                "--input",
                str(base_path),
                "--metric",
                EXACT,
                "--store",
                str(store_dir),
                "--cache",
                str(cache_path),
            ]
        )
        == 0
    )
    base_run = json.loads(capsys.readouterr().out)

    assert (
        main(
            [
                "run",
                "--input",
                str(cand_path),
                "--metric",
                EXACT,
                "--store",
                str(store_dir),
                "--cache",
                str(cache_path),
            ]
        )
        == 0
    )
    cand_run = json.loads(capsys.readouterr().out)
    # c1 was identical and hit the SQLite cache on the second run
    assert cand_run["rows"][0]["metrics"][EXACT]["cache_hit"] is True

    # Table output for run and runs show
    assert (
        main(
            [
                "runs",
                "show",
                cand_run["run_id"],
                "--store",
                str(store_dir),
                "--format",
                "table",
            ]
        )
        == 0
    )
    shown_table = capsys.readouterr().out
    assert "COVERAGE" in shown_table and "c2" in shown_table

    # runs list returns both runs
    assert main(["runs", "list", "--store", str(store_dir)]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [item["run_id"] for item in listed] == [
        base_run["run_id"],
        cand_run["run_id"],
    ]
    assert main(["runs", "list", "--store", str(store_dir), "--format", "table"]) == 0
    assert base_run["run_id"] in capsys.readouterr().out

    # runs check quality gate: baseline passes 1.0, candidate fails min-mean 0.9
    assert (
        main(
            [
                "runs",
                "check",
                base_run["run_id"],
                "--store",
                str(store_dir),
                "--min-coverage",
                "1.0",
                "--min-mean",
                f"{EXACT}=1.0",
                "--max-errors",
                "0",
            ]
        )
        == 0
    )
    gate_ok = json.loads(capsys.readouterr().out)
    assert gate_ok["passed"] is True

    assert (
        main(
            [
                "runs",
                "check",
                cand_run["run_id"],
                "--store",
                str(store_dir),
                "--min-coverage",
                "1.0",
                "--min-mean",
                f"{EXACT}=0.9",
                "--format",
                "table",
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "FAILED" in captured.out and "below min_mean" in captured.err

    # runs compare on paired experiment runs (same dataset, different app outputs)
    from tallyjudge import experiment

    questions = Dataset.from_records(
        [
            {"case_id": "c1", "user_input": "闭馆日？", "reference": "周一"},
            {"case_id": "c2", "user_input": "借期？", "reference": "14天"},
        ]
    )
    store = create_storage_backend("storage.local.jsonl", root=store_dir)

    @experiment
    def app_v1(row):
        return {"response": "周一" if row["case_id"] == "c1" else "14天"}

    @experiment
    def app_v2(row):
        return {"response": "周一" if row["case_id"] == "c1" else "7天"}

    exp_base = app_v1.run(questions, metrics=[create_metric(EXACT)], backend=store)
    exp_cand = app_v2.run(questions, metrics=[create_metric(EXACT)], backend=store)

    assert (
        main(
            [
                "runs",
                "compare",
                exp_base.run_id,
                exp_cand.run_id,
                "--store",
                str(store_dir),
                "--fail-on-regression",
            ]
        )
        == 1
    )
    comp_captured = capsys.readouterr()
    comp_json = json.loads(comp_captured.out)
    assert comp_json["metrics"][EXACT]["losses"] == 1
    assert "regression" in comp_captured.err

    assert (
        main(
            [
                "runs",
                "compare",
                exp_cand.run_id,
                exp_base.run_id,
                "--store",
                str(store_dir),
                "--fail-on-regression",
                "--format",
                "table",
            ]
        )
        == 0
    )
    win_table = capsys.readouterr().out
    assert "WINS" in win_table and "+1.0000" in win_table

    # Offline `tallyjudge run` outputs also pair directly via `runs compare`
    assert (
        main(
            [
                "runs",
                "compare",
                base_run["run_id"],
                cand_run["run_id"],
                "--store",
                str(store_dir),
                "--fail-on-regression",
            ]
        )
        == 1
    )
    offline_comp = json.loads(capsys.readouterr().out)
    assert offline_comp["metrics"][EXACT]["losses"] == 1

    # Malformed --option or --min-mean exits with code 2
    for bad_args in (
        [
            "runs",
            "analyze",
            base_run["run_id"],
            "--store",
            str(store_dir),
            "--analyzer",
            "analyzer.summary.by_field",
            "--option",
            "missing_equals",
        ],
        [
            "runs",
            "check",
            base_run["run_id"],
            "--store",
            str(store_dir),
            "--min-coverage",
            "1.5",
        ],
    ):
        with pytest.raises(SystemExit) as bad_exit:
            main(bad_args)
        assert bad_exit.value.code == 2
        capsys.readouterr()
