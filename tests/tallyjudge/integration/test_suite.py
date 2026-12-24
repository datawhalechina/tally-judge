import asyncio
import json

import pytest

from tallyjudge import (
    Dataset,
    EvaluationAborted,
    Evaluator,
    Suite,
    create_language_model,
    create_metric,
    create_storage_backend,
)
from tallyjudge.cli import main

FAITH = "metric.rag.faithfulness"
ROW = {
    "case_id": "hours",
    "user_input": "图书馆什么时候开放？",
    "response": "工作日上午九点开放，周末也开放。",
    "retrieved_contexts": ["图书馆公告：工作日上午九点开放。"],
}
SUITE = """
id = "suite.library.grounding"
revision = "1"

[dataset]
path = "samples.jsonl"

[models.judge]
plugin = "model.replay.jsonl"
path = {recording}

[metrics.grounded]
plugin = "metric.rag.faithfulness"
llm = "judge"

[execution]
max_concurrency = 2
"""


async def _record(client, path):
    client.chat_reply(json.dumps({"statements": ["工作日九点开放", "周末开放"]}))
    client.chat_reply(
        json.dumps(
            {
                "statements": [
                    {"statement": "工作日九点开放", "reason": "公告写明", "verdict": 1},
                    {"statement": "周末开放", "reason": "公告未提", "verdict": 0},
                ]
            }
        )
    )
    live = create_language_model(
        "model.openai_compatible.chat_completions", client=client, model="judge"
    )
    judge = create_language_model("model.replay.jsonl", path=path, llm=live)
    await Evaluator([create_metric(FAITH, llm=judge)]).arun(Dataset.from_records([ROW]))


@pytest.fixture
def suite_file(client, tmp_path):
    asyncio.run(_record(client, tmp_path / "judge.jsonl"))
    (tmp_path / "samples.jsonl").write_text(
        json.dumps(ROW, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    path = tmp_path / "suite.toml"
    path.write_text(
        SUITE.format(recording=json.dumps(str(tmp_path / "judge.jsonl"))),
        encoding="utf-8",
    )
    return path


@pytest.mark.asyncio
async def test_suite_scores_and_records_its_identity(suite_file, tmp_path):
    store = create_storage_backend("storage.local.jsonl", root=tmp_path / "runs")
    result = await Suite.load(suite_file).arun(backend=store, include_inputs=False)
    assert result.rows[0].metrics["grounded"].value == 0.5
    assert result.metadata["suite"] == {
        "id": "suite.library.grounding",
        "revision": "1",
    }
    assert result.execution_config["max_concurrency"] == 2
    assert result.input_for("hours") == ROW
    saved = store.load_run(result.run_id)
    assert saved.inputs is None
    details = saved.row_for("hours").metrics["grounded"].details
    assert details["statements"][1]["reason"] == "公告未提"


def test_aborted_suite_omits_inputs_from_storage(suite_file, tmp_path):
    overlay = tmp_path / "fail-fast.toml"
    overlay.write_text('[execution]\nfailure_policy = "raise"\n', encoding="utf-8")
    (tmp_path / "judge.jsonl").write_text("", encoding="utf-8")
    store = create_storage_backend("storage.local.jsonl", root=tmp_path / "runs")

    with pytest.raises(EvaluationAborted) as caught:
        Suite.load(suite_file, overlay).run(backend=store, include_inputs=False)

    partial = caught.value.partial_result
    assert partial.input_for("hours") == ROW
    saved = store.load_run(partial.run_id)
    assert saved.run_status == "aborted" and saved.inputs is None


@pytest.mark.asyncio
async def test_cancelled_suite_omits_inputs_from_storage(
    suite_file, tmp_path, monkeypatch
):
    from tallyjudge.plugins.models.replay import ReplayLanguageModel

    started = asyncio.Event()

    async def wait_for_cancellation(self, prompt, response_model):
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(ReplayLanguageModel, "agenerate", wait_for_cancellation)
    root = tmp_path / "runs"
    store = create_storage_backend("storage.local.jsonl", root=root)
    task = asyncio.create_task(
        Suite.load(suite_file).arun(backend=store, include_inputs=False)
    )
    await asyncio.wait_for(started.wait(), 3)
    task.cancel("caller cancellation")
    with pytest.raises(asyncio.CancelledError, match="caller cancellation"):
        await task

    [archive] = root.glob("run-*.jsonl")
    saved = store.load_run(archive.stem.removeprefix("run-"))
    assert saved.run_status == "cancelled" and saved.inputs is None


@pytest.mark.asyncio
async def test_overlay_replaces_a_named_model_without_touching_the_suite(
    suite_file, tmp_path
):
    other = tmp_path / "other-judge.jsonl"
    other.write_bytes((tmp_path / "judge.jsonl").read_bytes())
    overlay = tmp_path / "overlay.toml"
    overlay.write_text(
        f'[models.judge]\nplugin = "model.replay.jsonl"\npath = {json.dumps(str(other))}\n',
        encoding="utf-8",
    )
    base = await Suite.load(suite_file).arun()
    swapped = Suite.load(suite_file, overlay)
    assert swapped.effective_config()["models"]["judge"]["path"] == str(other)
    result = await swapped.arun()
    assert result.rows[0].metrics["grounded"].value == 0.5
    assert (
        result.metrics["grounded"]["config_snapshot"]
        != base.metrics["grounded"]["config_snapshot"]
    )


@pytest.mark.asyncio
async def test_client_is_created_inside_the_run(suite_file, tmp_path, monkeypatch):
    (tmp_path / "suite_clients.py").write_text(
        "import json\n"
        "from tallyjudge.sdk.testing import ScriptedClient\n"
        "def make():\n"
        "    client = ScriptedClient()\n"
        "    client.chat_reply(json.dumps({'statements': []}))\n"
        "    return client\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    overlay = tmp_path / "live.toml"
    overlay.write_text(
        "[models.judge]\n"
        'plugin = "model.openai_compatible.chat_completions"\n'
        'client = "suite_clients:make"\n'
        'model = "judge"\n',
        encoding="utf-8",
    )
    result = await Suite.load(suite_file, overlay).arun()
    score = result.rows[0].metrics["grounded"]
    assert (score.status, score.error.code) == ("undefined", "no_statements")
    assert score.usage.generation.requests == 1


def test_command_line_shows_and_runs_a_suite(suite_file, tmp_path, capsys):
    assert main(["suite", "show", str(suite_file)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["metrics"]["grounded"]["llm"] == "judge"
    assert (
        main(["suite", "run", str(suite_file), "--store", str(tmp_path / "runs")]) == 0
    )
    printed = json.loads(capsys.readouterr().out)
    stored = create_storage_backend("storage.local.jsonl", root=tmp_path / "runs")
    saved = stored.load_run(printed["run_id"])
    assert "inputs" not in printed and saved.input_for("hours") == ROW
    assert saved.summary["grounded"]["mean"] == 0.5


def test_suite_partial_field_overlay_and_cache_events(suite_file, tmp_path):
    other = tmp_path / "other-judge.jsonl"
    other.write_bytes((tmp_path / "judge.jsonl").read_bytes())
    cache_path = tmp_path / "suite-cache.sqlite"
    events_dir = tmp_path / "suite-events"

    # Partial overlay omits `plugin` on models.judge and metrics.grounded, and only adds timeout on execution
    overlay = tmp_path / "partial.toml"
    overlay.write_text(
        f"[models.judge]\npath = {json.dumps(str(other))}\n\n"
        '[metrics.grounded]\ninput_map = { user_input = "user_input" }\n\n'
        "[execution]\ntimeout = 30.0\n\n"
        f'[cache]\nplugin = "cache.local.sqlite"\npath = {json.dumps(str(cache_path))}\n\n'
        f'[events]\nplugin = "event.local.jsonl"\nroot = {json.dumps(str(events_dir))}\n',
        encoding="utf-8",
    )
    loaded = Suite.load(suite_file, overlay)
    cfg = loaded.effective_config()
    assert cfg["models"]["judge"] == {
        "plugin": "model.replay.jsonl",
        "path": str(other),
    }
    assert cfg["metrics"]["grounded"]["plugin"] == FAITH
    assert cfg["metrics"]["grounded"]["llm"] == "judge"
    assert cfg["execution"] == {"max_concurrency": 2, "timeout": 30.0}

    first = loaded.run()
    assert first.rows[0].metrics["grounded"].cache_hit is False
    assert list(events_dir.glob("events-*.jsonl"))

    second = loaded.run()
    assert second.rows[0].metrics["grounded"].cache_hit is True
    assert second.rows[0].metrics["grounded"].value == 0.5
