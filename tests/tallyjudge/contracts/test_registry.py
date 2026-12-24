import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pkgutil import resolve_name

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from tallyjudge import (
    MetricResult,
    create_cache_backend,
    create_embedding_model,
    create_event_sink,
    create_language_model,
    create_metric,
    create_storage_backend,
)
from tallyjudge.plugins.metrics.text.exact_match import ExactMatchMetric
from tallyjudge.plugins.metrics.text.string_presence import StringPresenceMetric
from tallyjudge.registry import PluginRegistry, PluginSpec, registry
from tallyjudge.registry.builtins import BUILTINS
from tallyjudge.registry.registry import KINDS
from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.errors import PluginError
from tallyjudge.sdk.metrics import Metric, MetricBase, MetricSpec

exact: Metric = ExactMatchMetric()
presence: Metric = StringPresenceMetric()


BUILTIN_PLUGINS = [spec for spec in BUILTINS if isinstance(spec, PluginSpec)]


def registry_kinds():
    return list(PluginRegistry(BUILTINS).kinds())


def test_builtin_configuration_is_strict_and_rejects_unknown_fields():
    for spec in BUILTIN_PLUGINS:
        assert isinstance(spec.factory, str)
        config = getattr(resolve_name(spec.factory), "Config", EmptyConfig)
        assert config.model_config.get("strict") is True, spec.id
        assert config.model_config.get("extra") == "forbid", spec.id


@pytest.mark.parametrize(
    "plugin_id,settings",
    [
        ("metric.conversation.criteria", {"criteria": 1}),
        ("metric.custom.numeric", {"criteria": "quality", "strictness": True}),
        ("metric.custom.categorical", {"criteria": "quality", "labels": [1]}),
        ("metric.custom.rubric_with_reference", {"rubrics": {"a": 1}}),
        ("metric.custom.rubric_without_reference", {"rubrics": []}),
        ("metric.data.json_schema", {"allow_markdown_fence": "yes"}),
        ("metric.data.table_comparison", {"mode": "invalid"}),
        ("metric.rag.answer_accuracy", {"max_retries": True}),
        ("metric.rag.answer_correctness", {"beta": True}),
        ("metric.rag.answer_relevance", {"strictness": "3"}),
        ("metric.rag.context_precision_with_reference", {"concurrency": True}),
        ("metric.rag.context_precision_without_reference", {"concurrency": "4"}),
        ("metric.rag.context_relevance", {"max_retries": "5"}),
        ("metric.rag.factual_correctness", {"beta": True}),
        ("metric.rag.faithfulness", {"revision": 2}),
        ("metric.rag.noise_sensitivity", {"revision": 2}),
        ("metric.rag.response_groundedness", {"max_retries": False}),
        ("metric.retrieval.text_context_precision", {"threshold": "0.5"}),
        ("metric.retrieval.text_context_recall", {"threshold": True}),
        ("metric.text.semantic_similarity", {"threshold": True}),
        ("metric.text.string_similarity", {"distance_measure": 1}),
    ],
)
def test_invalid_metric_settings_are_rejected_by_describe_and_create(
    plugin_id, settings, client
):
    spec = registry.spec(plugin_id)
    for name in spec.required_distributions:
        try:
            distribution(name)
        except PackageNotFoundError:
            pytest.skip(f"{plugin_id} requires {name}")
    models = {
        "language_model": create_language_model(
            "model.openai_compatible.chat_completions", client=client, model="test"
        ),
        "embedding_model": create_embedding_model(
            "embedding.openai_compatible.embeddings", client=client, model="test"
        ),
    }
    dependencies = {name: models[kind] for name, kind in spec.dependencies.items()}
    for options, message in (
        (settings, "Invalid plugin configuration"),
        ({"unknown_option": 1}, "Unknown plugin configuration fields"),
    ):
        with pytest.raises(PluginError, match=message):
            registry.describe(plugin_id, **options)
        with pytest.raises(PluginError, match=message):
            create_metric(plugin_id, **dependencies, **options)
    assert not client.calls


@pytest.mark.parametrize(
    "plugin_id,create,settings",
    [
        ("storage.local.jsonl", create_storage_backend, {"root": b"runs"}),
        ("event.local.jsonl", create_event_sink, {"root": b"runs"}),
        (
            "cache.local.sqlite",
            create_cache_backend,
            {"path": ":memory:", "namespace": b"a"},
        ),
    ],
)
def test_local_backend_settings_are_checked_by_factory_and_constructor(
    plugin_id, create, settings
):
    factory = registry.spec(plugin_id).factory
    assert isinstance(factory, str)
    constructor = resolve_name(factory)
    with pytest.raises(ValidationError):
        constructor(**settings)
    with pytest.raises(PluginError, match="Invalid plugin configuration"):
        create(plugin_id, **settings)
    with pytest.raises(TypeError, match="unknown_option"):
        constructor(**settings, unknown_option=True)
    with pytest.raises(PluginError, match="Unknown plugin configuration fields"):
        create(plugin_id, **settings, unknown_option=True)


def test_lazy_list_describe_and_construct_in_fresh_process():
    code = """
import sys
from tallyjudge import Evaluator, Suite
from tallyjudge.cli import main
from tallyjudge.registry import registry
assert main(['metrics', 'list']) == 0
assert main(['plugins', 'list']) == 0
assert main(['plugins', 'list', '--format', 'table']) == 0
assert {spec.id for spec in registry.list(kind='synthesis')} == {
    'synthesis.testset.single_hop', 'synthesis.testset.multi_hop', 'synthesis.testset.mixed', 'synthesis.testset.rag',
}
assert {spec.id for spec in registry.list(kind='storage')} == {'storage.local.memory', 'storage.local.jsonl'}
assert {spec.id for spec in registry.list(kind='cache')} == {'cache.local.sqlite'}
assert {spec.id for spec in registry.list(kind='event')} == {'event.local.jsonl', 'event.mlflow.tracking'}
assert {spec.id for spec in registry.list(kind='optimization')} == {'optimization.prompt.genetic', 'optimization.prompt.dspy_mipro'}
assert not any(name.startswith('tallyjudge.plugins.') for name in sys.modules)
settings = {'metric.custom.numeric': {'criteria': 'quality'}, 'metric.custom.categorical': {'criteria': 'quality', 'labels': ['yes', 'no']}}
for plugin in registry.list(kind='metric'):
    assert registry.describe(plugin.id, **settings.get(plugin.id, {})).id == plugin.id
    if not plugin.dependencies and not plugin.required_distributions:
        assert registry.create(plugin.id).spec.id == plugin.id
assert not {'rapidfuzz', 'ragas', 'langchain', 'langchain_core', 'openai', 'instructor', 'PIL', 'networkx', 'sknetwork'}.intersection(sys.modules)
"""
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert process.returncode == 0, process.stderr


def test_registry_failures_and_explicit_replace():
    registry = PluginRegistry(BUILTINS)
    with pytest.raises(PluginError, match="Unknown plugin"):
        registry.create("unknown")
    with pytest.raises(PluginError, match="already registered"):
        registry.register(BUILTIN_PLUGINS[0])
    registry.register(BUILTIN_PLUGINS[0], replace=True)
    assert len(registry.list(kind="metric")) == len(
        [spec for spec in BUILTIN_PLUGINS if spec.kind == "metric"]
    )
    assert len(registry.list(kind="model")) == 2
    with pytest.raises(PluginError, match="configuration"):
        registry.create("metric.text.exact_match", model="unexpected")
    registry.register(PluginSpec("wrong", "metric", 1, ExactMatchMetric))
    with pytest.raises(PluginError, match="must match"):
        registry.create("wrong")
    with pytest.raises(PluginError, match="matching MetricSpec"):
        registry.describe("wrong")
    registry.register(PluginSpec("version", "metric", 99, "must_not_import:Factory"))
    with pytest.raises(PluginError, match="api_version"):
        registry.create("version")
    registry.register(PluginSpec("unloaded", "metric", 1, "must_not_import:Factory"))
    with pytest.raises(PluginError, match="Cannot load.*unloaded") as unloaded:
        registry.create("unloaded")
    assert isinstance(unloaded.value.__cause__, ModuleNotFoundError)
    registry.register(
        PluginSpec(
            "absent",
            "metric",
            1,
            ExactMatchMetric,
            ("tallyjudge-nonexistent-test-sdk",),
        )
    )
    with pytest.raises(PluginError, match="Missing optional distribution"):
        registry.create("absent")


def test_custom_schema_factory_and_snapshot():
    class Settings(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        score: float = 0.5

    class ConstantMetric(MetricBase):
        spec = MetricSpec("metric.test.constant", "1", {"response": str})

        def __init__(self, score=0.5):
            self.value = score

        async def ascore(self, response):
            return MetricResult(self.value)

        def config_snapshot(self):
            return {"score": self.value}

    def factory(**config):
        return ConstantMetric(**Settings(**config).model_dump())

    factory.spec = ConstantMetric.spec
    factory.Config = Settings
    registry = PluginRegistry(
        [PluginSpec(ConstantMetric.spec.id, "metric", 1, factory)]
    )
    assert registry.describe(ConstantMetric.spec.id) is ConstantMetric.spec
    metric = registry.create(ConstantMetric.spec.id, score=0.75)
    assert metric.config_snapshot() == {"score": 0.75}
    with pytest.raises(PluginError, match="Invalid plugin configuration"):
        registry.create(ConstantMetric.spec.id, score="not a number")


def test_construction_errors_preserve_cause_and_plugin_id():
    original = ValueError("API key is missing")

    def broken_factory():
        raise original

    registry = PluginRegistry(
        [PluginSpec("metric.test.constructor", "metric", 1, broken_factory)]
    )
    with pytest.raises(PluginError, match="metric.test.constructor") as caught:
        registry.create("metric.test.constructor")
    assert caught.value.__cause__ is original


def test_registered_event_sink_requires_its_declared_id():
    class Recorder:
        def emit(self, event):
            pass

    class MislabeledRecorder(Recorder):
        plugin_id = "event.test.other"

    for factory in (Recorder, MislabeledRecorder):
        spec = PluginSpec("event.test.recorder", "event", 1, factory)
        registry = PluginRegistry([spec])
        with pytest.raises(PluginError) as caught:
            registry.create(spec.id)
        assert spec.id in str(caught.value)


def test_missing_named_scorer_fails_at_construction():
    class Incomplete(MetricBase):
        spec = MetricSpec("metric.test.incomplete", "1", {})

    registry = PluginRegistry([PluginSpec(Incomplete.spec.id, "metric", 1, Incomplete)])
    with pytest.raises(PluginError, match="metric.test.incomplete") as caught:
        registry.create(Incomplete.spec.id)
    assert isinstance(caught.value.__cause__, TypeError)


def test_builtin_manifest_matches_the_plugin_class_declarations():
    from tallyjudge.sdk.plugin import declared_kinds, declared_plugins

    assert list(declared_plugins("tallyjudge.plugins")) == BUILTIN_PLUGINS
    assert [kind.kind for kind in declared_kinds("tallyjudge.plugins")] == [
        "optimization",
        "synthesis",
    ]
    assert registry_kinds() == [*KINDS, "optimization", "synthesis"]
