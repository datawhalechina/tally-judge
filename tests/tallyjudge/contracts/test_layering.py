import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[3] / "tallyjudge"
ALLOWED = {
    "api": {"api", "sdk", "engine", "registry"},
    "sdk": {"sdk"},
    "engine": {"sdk", "engine"},
    "registry": {"sdk", "registry"},
    "plugins": {"sdk", "plugins"},
}
ALLOWED_IMPORTS_BY_FILE = {
    "api/controls.py": {
        "plugins.controls.CONTROL_FIELDS",
        "plugins.controls.CONTROL_PREFIXES",
        "plugins.controls.dataset_bound",
    },
    "api/factories.py": {
        "plugins.optimization.contract.PromptOptimizer",
        "plugins.synthesis.contract.Synthesizer",
    },
    "api/metrics.py": {"plugins.metrics.custom.FunctionMetric"},
    "plugins/optimization/_experiment.py": {
        "engine.config.ExecutionConfig",
        "engine.scheduler.run_tasks",
    },
}
PACKS = {"metrics", "synthesis", "optimization"}
ADAPTERS = {
    "agents",
    "models",
    "embeddings",
    "storage",
    "cache",
    "tracing",
    "adapters",
    "versioning",
}
DOMAIN_FIELDS = (
    "user_input",
    "retrieved_contexts",
    "retrieved_context_ids",
    "reference_contexts",
    "reference_context_ids",
    "chunk_id",
    "testset_size",
    "holdout",
)


def _imported(path: Path) -> set[tuple[str, ...]]:
    package = ".".join(("tallyjudge", *path.parent.relative_to(PACKAGE).parts))
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            names = [f"{module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            parts = tuple(name.split("."))
            if parts[0] == "tallyjudge":
                modules.add(parts[1:])
    return modules


@pytest.mark.parametrize("layer", sorted(ALLOWED))
def test_layer_imports_only_the_layers_below_it(layer):
    for path in (PACKAGE / layer).rglob("*.py"):
        relative = path.relative_to(PACKAGE).as_posix()
        outside_layer = {
            ".".join(module) or "tallyjudge"
            for module in _imported(path)
            if not module or module[0] not in ALLOWED[layer]
        }
        unexpected = outside_layer - ALLOWED_IMPORTS_BY_FILE.get(relative, set())
        assert not unexpected, f"{relative} imports {sorted(unexpected)}"


def test_packs_do_not_import_adapters():
    for pack in PACKS:
        for path in (PACKAGE / "plugins" / pack).rglob("*.py"):
            reached = {
                module[1]
                for module in _imported(path)
                if len(module) > 1 and module[0] == "plugins"
            }
            assert not reached & ADAPTERS, f"{path.relative_to(PACKAGE)}: {reached}"


@pytest.mark.parametrize("layer", ["sdk", "engine"])
def test_kernel_names_no_domain_fields(layer):
    for path in (PACKAGE / layer).rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        found = [field for field in DOMAIN_FIELDS if field in source]
        assert not found, f"{path.relative_to(PACKAGE)} names {found}"
