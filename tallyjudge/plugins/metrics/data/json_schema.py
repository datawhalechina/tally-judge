"""Deterministic JSON syntax and JSON Schema compliance metric without extra dependencies."""

import json
import math
import re
from typing import Any

from tallyjudge.plugins.metrics.workflow._json import json_equal
from tallyjudge.sdk.config import EmptyConfig
from tallyjudge.sdk.dataset import canonical_sha256
from tallyjudge.sdk.metrics import MetricBase, MetricSpec
from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.results import MetricResult

_FENCE_RE = re.compile(
    r"^\s*```(?:json)?[ \t]*\r?\n(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_KNOWN_TYPES = frozenset(
    ("object", "array", "string", "integer", "number", "boolean", "null")
)


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) in (int, float) and math.isfinite(value)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def _check_schema_definition(schema: Any, root: dict[str, Any]) -> None:
    if not isinstance(schema, dict):
        raise ValueError("JSON Schema node must be a dict")
    if "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(
                f"Only local '#/...' JSON Schema $ref is supported: {ref!r}"
            )
        _resolve_ref(ref, root)
    expected_type = schema.get("type")
    if expected_type is not None:
        names = [expected_type] if isinstance(expected_type, str) else expected_type
        if (
            not isinstance(names, list)
            or not names
            or any(n not in _KNOWN_TYPES for n in names)
        ):
            raise ValueError(
                f"Unsupported JSON Schema type declaration: {expected_type!r}"
            )
    if "pattern" in schema:
        if not isinstance(schema["pattern"], str):
            raise ValueError("JSON Schema 'pattern' must be a string")
        re.compile(schema["pattern"])
    for key in ("properties", "$defs", "definitions"):
        sub = schema.get(key)
        if sub is not None:
            if not isinstance(sub, dict):
                raise ValueError(f"JSON Schema '{key}' must be an object")
            for child in sub.values():
                _check_schema_definition(child, root)
    items = schema.get("items")
    if isinstance(items, dict):
        _check_schema_definition(items, root)
    elif isinstance(items, list):
        for elem in items:
            _check_schema_definition(elem, root)
    elif items is not None and not isinstance(items, bool):
        raise ValueError("JSON Schema 'items' must be a dict, list, or bool")
    prefix_items = schema.get("prefixItems")
    if prefix_items is not None:
        if not isinstance(prefix_items, list):
            raise ValueError("JSON Schema 'prefixItems' must be a list")
        for elem in prefix_items:
            _check_schema_definition(elem, root)
    additional = schema.get("additionalProperties")
    if isinstance(additional, dict):
        _check_schema_definition(additional, root)
    elif additional is not None and not isinstance(additional, bool):
        raise ValueError("JSON Schema 'additionalProperties' must be a dict or bool")
    for branch_key in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(branch_key)
        if branches is not None:
            if not isinstance(branches, list) or not branches:
                raise ValueError(f"JSON Schema '{branch_key}' must be a non-empty list")
            for branch in branches:
                _check_schema_definition(branch, root)


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    target: Any = root
    for part in ref[2:].split("/"):
        token = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(target, dict) or token not in target:
            raise ValueError(f"Unresolvable JSON Schema $ref: {ref!r}")
        target = target[token]
    if not isinstance(target, dict):
        raise ValueError(f"JSON Schema $ref target is not a schema object: {ref!r}")
    return target


def _validate(
    value: Any,
    schema: dict[str, Any],
    root: dict[str, Any],
    path: str,
    errors: list[dict[str, str]],
) -> None:
    if "$ref" in schema:
        _validate(value, _resolve_ref(schema["$ref"], root), root, path, errors)
        siblings = {k: v for k, v in schema.items() if k != "$ref"}
        if siblings:
            _validate(value, siblings, root, path, errors)
        return

    for sub in schema.get("allOf", ()):
        _validate(value, sub, root, path, errors)

    if "anyOf" in schema:
        if not any(
            not _branch_errors(value, sub, root, path) for sub in schema["anyOf"]
        ):
            errors.append(
                {"path": path, "message": "value did not match anyOf branches"}
            )
            return

    if "oneOf" in schema:
        matched = sum(
            not _branch_errors(value, sub, root, path) for sub in schema["oneOf"]
        )
        if matched != 1:
            errors.append(
                {
                    "path": path,
                    "message": f"expected exactly 1 matching oneOf branch, matched {matched}",
                }
            )
            return

    if "const" in schema and not json_equal(value, schema["const"]):
        errors.append({"path": path, "message": "value does not match const"})
        return

    if "enum" in schema and not any(json_equal(value, opt) for opt in schema["enum"]):
        errors.append({"path": path, "message": "value is not in enum"})
        return

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = (expected_type,) if isinstance(expected_type, str) else expected_type
        if not any(_matches_type(value, t) for t in allowed):
            errors.append(
                {
                    "path": path,
                    "message": f"expected type {expected_type}, got {type(value).__name__}",
                }
            )
            return

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(
                {
                    "path": path,
                    "message": f"length {len(value)} < minLength {schema['minLength']}",
                }
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(
                {
                    "path": path,
                    "message": f"length {len(value)} > maxLength {schema['maxLength']}",
                }
            )
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(
                {
                    "path": path,
                    "message": f"string does not match pattern {schema['pattern']!r}",
                }
            )

    elif type(value) in (int, float):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(
                {"path": path, "message": f"{value} < minimum {schema['minimum']}"}
            )
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(
                {"path": path, "message": f"{value} > maximum {schema['maximum']}"}
            )
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(
                {
                    "path": path,
                    "message": f"{value} <= exclusiveMinimum {schema['exclusiveMinimum']}",
                }
            )
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(
                {
                    "path": path,
                    "message": f"{value} >= exclusiveMaximum {schema['exclusiveMaximum']}",
                }
            )

    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(
                {
                    "path": path,
                    "message": f"item count {len(value)} < minItems {schema['minItems']}",
                }
            )
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(
                {
                    "path": path,
                    "message": f"item count {len(value)} > maxItems {schema['maxItems']}",
                }
            )
        if schema.get("uniqueItems"):
            seen: list[Any] = []
            for item in value:
                if any(json_equal(item, prev) for prev in seen):
                    errors.append(
                        {"path": path, "message": "array contains duplicate items"}
                    )
                    break
                seen.append(item)
        prefix_schemas = schema.get("prefixItems")
        item_schema = schema.get("items")
        if isinstance(prefix_schemas, list):
            for idx, sub_schema in enumerate(prefix_schemas[: len(value)]):
                _validate(value[idx], sub_schema, root, f"{path}[{idx}]", errors)
            tail_start = len(prefix_schemas)
            if item_schema is False and len(value) > tail_start:
                errors.append(
                    {
                        "path": f"{path}[{tail_start}]",
                        "message": "additional tuple items are not allowed",
                    }
                )
            elif isinstance(item_schema, dict):
                for idx in range(tail_start, len(value)):
                    _validate(value[idx], item_schema, root, f"{path}[{idx}]", errors)
        elif isinstance(item_schema, list):
            for idx, sub_schema in enumerate(item_schema[: len(value)]):
                _validate(value[idx], sub_schema, root, f"{path}[{idx}]", errors)
        elif isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                _validate(item, item_schema, root, f"{path}[{idx}]", errors)
        elif item_schema is False and value:
            errors.append({"path": f"{path}[0]", "message": "items are not allowed"})

    elif isinstance(value, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", ()):
            if req not in value:
                errors.append(
                    {
                        "path": f"{path}.{req}",
                        "message": f"missing required property {req!r}",
                    }
                )
        additional = schema.get("additionalProperties", True)
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in props:
                _validate(child, props[key], root, child_path, errors)
            elif additional is False:
                errors.append(
                    {
                        "path": child_path,
                        "message": f"additional property {key!r} is not allowed",
                    }
                )
            elif isinstance(additional, dict):
                _validate(child, additional, root, child_path, errors)


def _branch_errors(
    value: Any, schema: dict[str, Any], root: dict[str, Any], path: str
) -> list[dict[str, str]]:
    branch_errs: list[dict[str, str]] = []
    _validate(value, schema, root, path, branch_errs)
    return branch_errs


class JsonSchemaConfig(EmptyConfig):
    json_schema: dict[str, Any] | None = None
    allow_markdown_fence: bool = False


class JsonSchemaMetric(MetricBase):
    """Score 1.0 when response is valid JSON conforming to the optional JSON Schema, else 0.0."""

    plugin = Plugin("metric")
    Config = JsonSchemaConfig
    spec = MetricSpec(
        "metric.data.json_schema",
        "1",
        {"response": str},
        value_range=(0.0, 1.0),
    )

    def __init__(
        self,
        *,
        json_schema: dict[str, Any] | None = None,
        allow_markdown_fence: bool = False,
    ) -> None:
        config = JsonSchemaConfig(
            json_schema=json_schema,
            allow_markdown_fence=allow_markdown_fence,
        )
        if config.json_schema is not None:
            _check_schema_definition(config.json_schema, config.json_schema)
        self.json_schema = config.json_schema
        self.allow_markdown_fence = config.allow_markdown_fence
        self._schema_digest = (
            canonical_sha256(config.json_schema)
            if config.json_schema is not None
            else None
        )

    def config_snapshot(self) -> dict[str, Any]:
        return {
            "allow_markdown_fence": self.allow_markdown_fence,
            "schema_sha256": self._schema_digest,
        }

    async def ascore(self, response: str) -> MetricResult:
        text = response
        if self.allow_markdown_fence:
            matched = _FENCE_RE.match(text)
            if matched:
                text = matched.group(1)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            msg = f"invalid JSON: {exc.msg}"
            return MetricResult(
                0.0,
                reason=f"$: {msg}",
                details={
                    "valid_json": False,
                    "errors": [{"path": "$", "message": msg}],
                },
            )
        if isinstance(parsed, float) and not math.isfinite(parsed):
            msg = "non-finite JSON number"
            return MetricResult(
                0.0,
                reason=f"$: {msg}",
                details={
                    "valid_json": False,
                    "errors": [{"path": "$", "message": msg}],
                },
            )
        errors: list[dict[str, str]] = []
        if self.json_schema is not None:
            _validate(parsed, self.json_schema, self.json_schema, "$", errors)
        reason = f"{errors[0]['path']}: {errors[0]['message']}" if errors else None
        return MetricResult(
            0.0 if errors else 1.0,
            reason=reason,
            details={"valid_json": True, "errors": errors},
        )
