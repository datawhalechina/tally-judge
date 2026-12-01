import collections
from pathlib import Path

from tallyjudge.registry import registry

TARGET = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "evaluate"
    / "reference"
    / "fields.md"
)
SETTINGS = {
    "metric.custom.numeric": {"criteria": "x"},
    "metric.custom.categorical": {"criteria": "x", "labels": ["a", "b"]},
    "metric.conversation.criteria": {"criteria": "x"},
}
FIELDS = (
    "user_input",
    "response",
    "reference",
    "retrieved_contexts",
    "reference_contexts",
    "retrieved_context_ids",
    "reference_context_ids",
    "messages",
    "trace",
    "expected_tools",
    "expected_calls",
    "forbidden_tools",
    "final_state",
    "expected_state",
    "rubrics",
)
TABLE = "| 字段 | 使用它的内置指标 |\n| --- | --- |\n"

if __name__ == "__main__":
    users = collections.defaultdict(list)
    for spec in registry.list(kind="metric"):
        described = registry.describe(spec.id, **SETTINGS.get(spec.id, {}))
        for name in described.inputs:
            users[name].append(f"`{spec.id.removeprefix('metric.')}`")
    assert set(users) == set(FIELDS), set(users) ^ set(FIELDS)
    rows = "".join(
        f"| `{name}` | {'、'.join(sorted(users[name]))} |\n" for name in FIELDS
    )
    page = TARGET.read_text(encoding="utf-8")
    TARGET.write_text(page[: page.index(TABLE) + len(TABLE)] + rows, encoding="utf-8")
