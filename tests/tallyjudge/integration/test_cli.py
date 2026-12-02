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
