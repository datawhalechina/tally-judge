import subprocess
import tomllib
from contextlib import AsyncExitStack
from importlib import import_module
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tallyjudge.api._dataset import read_jsonl_dataset
from tallyjudge.api.evaluator import Evaluator
from tallyjudge.engine.config import ExecutionConfig
from tallyjudge.registry import registry
from tallyjudge.sdk._git import git_revision
from tallyjudge.sdk.cache import ScoreCache
from tallyjudge.sdk.events import EventSink
from tallyjudge.sdk.metrics import MetricBinding
from tallyjudge.sdk.results import RunResult
from tallyjudge.sdk.storage import StorageBackend
from tallyjudge.sdk.sync import run_sync

MERGED_BY_NAME = ("models", "metrics")


class _Plugin(BaseModel):
    model_config = ConfigDict(extra="allow")
    plugin: str


class _Metric(_Plugin):
    input_map: dict[str, str] = {}


class _Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    id_field: str = "case_id"


class SuiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    dataset: _Dataset
    models: dict[str, _Plugin] = {}
    task: _Plugin | None = None
    cache: _Plugin | None = None
    events: _Plugin | None = None
    metrics: dict[str, _Metric] = Field(min_length=1)
    execution: dict[str, Any] = {}


def _merge_named(
    section: str, base: dict[str, Any], overlay: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(base)
    for name, entry in overlay.items():
        previous = base.get(name)
        if (
            isinstance(previous, dict)
            and isinstance(entry, dict)
            and ("plugin" not in entry or entry["plugin"] == previous.get("plugin"))
        ):
            combined = {**previous, **entry}
            if (
                section == "metrics"
                and isinstance(previous.get("input_map"), dict)
                and isinstance(entry.get("input_map"), dict)
            ):
                combined["input_map"] = {
                    **previous["input_map"],
                    **entry["input_map"],
                }
            merged[name] = combined
        else:
            merged[name] = entry
    return merged


def _layer(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if key in MERGED_BY_NAME and isinstance(value, dict):
            merged[key] = _merge_named(key, base.get(key, {}), value)
        elif (
            key == "execution"
            and isinstance(base.get("execution"), dict)
            and isinstance(value, dict)
        ):
            merged[key] = {**base["execution"], **value}
        else:
            merged[key] = value
    return merged


class Suite:
    """An evaluation described in a TOML file: dataset, models, metrics and execution."""

    def __init__(self, config: SuiteConfig, root: Path) -> None:
        self.config = config
        self.root = root

    @classmethod
    def load(cls, path: str | Path, *overlays: str | Path) -> "Suite":
        """Read a suite and layer overlay files over it; models and metrics merge by name."""
        path = Path(path)
        data: dict[str, Any] = {}
        for layer in (path, *map(Path, overlays)):
            data = _layer(data, tomllib.loads(layer.read_text(encoding="utf-8")))
        return cls(SuiteConfig.model_validate(data), path.resolve().parent)

    def effective_config(self) -> dict[str, Any]:
        """Return the configuration after overlays, as it will be run."""
        return self.config.model_dump(mode="json", exclude_none=True)

    def _metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "suite": {"id": self.config.id, "revision": self.config.revision}
        }
        try:
            metadata["git_commit"] = git_revision(self.root)
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass
        return metadata

    async def arun(
        self,
        *,
        backend: StorageBackend | None = None,
        include_inputs: bool = True,
        cache: ScoreCache | None = None,
        event_sink: EventSink | None = None,
    ) -> RunResult:
        """Run the suite and record its ID and revision.

        With a backend, include_inputs controls whether the saved run contains
        the original samples. The returned result retains them in memory.
        """
        async with AsyncExitStack() as stack:
            models: dict[str, Any] = {}

            async def settings(entry: _Plugin) -> dict[str, Any]:
                spec = registry.spec(entry.plugin)
                values = dict(entry.model_extra or {})
                for name, kind in {
                    **spec.dependencies,
                    **spec.optional_dependencies,
                }.items():
                    if name in values:
                        values[name] = (
                            await client(values[name])
                            if kind == "client"
                            else await model(values[name])
                        )
                return values

            async def client(path: str) -> Any:
                module, name = path.split(":")
                created = getattr(import_module(module), name)()
                if hasattr(created, "__aenter__"):
                    created = await stack.enter_async_context(created)
                return created

            async def model(name: str) -> Any:
                if name not in models:
                    entry = self.config.models[name]
                    models[name] = registry.create(
                        entry.plugin, **await settings(entry)
                    )
                return models[name]

            bindings = [
                MetricBinding(
                    registry.create_for_kind(
                        "metric", entry.plugin, **await settings(entry)
                    ),
                    key,
                    entry.input_map,
                )
                for key, entry in self.config.metrics.items()
            ]
            task = self.config.task
            runner = (
                None
                if task is None
                else registry.create_for_kind(
                    "runner", task.plugin, **await settings(task)
                )
            )
            active_cache = (
                cache
                if cache is not None
                else (
                    None
                    if self.config.cache is None
                    else registry.create_for_kind(
                        "cache",
                        self.config.cache.plugin,
                        **await settings(self.config.cache),
                    )
                )
            )
            active_events = (
                event_sink
                if event_sink is not None
                else (
                    None
                    if self.config.events is None
                    else registry.create_for_kind(
                        "event",
                        self.config.events.plugin,
                        **await settings(self.config.events),
                    )
                )
            )
            evaluator = Evaluator(
                bindings,
                config=ExecutionConfig(**self.config.execution),
                backend=backend,
                include_inputs=include_inputs,
                cache=active_cache,
                event_sink=active_events,
            )
            source = self.config.dataset
            dataset = read_jsonl_dataset(
                self.root / source.path, id_field=source.id_field
            )
            return await evaluator._arun(dataset, None, runner, self._metadata())

    def run(
        self,
        *,
        backend: StorageBackend | None = None,
        include_inputs: bool = True,
        cache: ScoreCache | None = None,
        event_sink: EventSink | None = None,
    ) -> RunResult:
        """Run synchronously, optionally omitting original samples from storage.

        Use arun inside an active event loop.
        """
        return run_sync(
            lambda: self.arun(
                backend=backend,
                include_inputs=include_inputs,
                cache=cache,
                event_sink=event_sink,
            ),
            "arun",
        )
