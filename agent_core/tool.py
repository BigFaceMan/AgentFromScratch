from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from model_ai.types import ToolSpec


AgentToolUpdateCallback = Callable[["AgentToolResult"], None]


@dataclass(slots=True)
class ToolExecutionContext:
    cwd: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AgentToolResult:
    content: str
    details: Any = field(default_factory=dict)
    is_error: bool = False
    terminate: bool = False


@dataclass(slots=True)
class AgentTool:
    name: str
    description: str
    parameters: Mapping[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    execution_mode: Literal["sequential", "parallel"] = "sequential"

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    def prepare_arguments(self, args: Mapping[str, Any]) -> Mapping[str, Any]:
        return args

    def execute(
        self,
        tool_call_id: str,
        args: Mapping[str, Any],
        context: ToolExecutionContext,
        on_update: AgentToolUpdateCallback | None = None,
    ) -> AgentToolResult:
        raise NotImplementedError


def parse_tool_arguments(raw: str | None) -> dict[str, Any]:
    if raw is None or raw.strip() == "":
        return {}

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return data


def validate_tool_arguments(tool: AgentTool, args: Mapping[str, Any]) -> dict[str, Any]:
    prepared = dict(tool.prepare_arguments(args))
    schema = dict(tool.parameters or {})
    if schema.get("type", "object") != "object":
        return prepared

    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        properties = {}

    for name, prop_schema in properties.items():
        if name not in prepared and isinstance(prop_schema, Mapping) and "default" in prop_schema:
            prepared[name] = prop_schema["default"]

    required = schema.get("required", [])
    if not isinstance(required, list):
        required = []

    missing = [name for name in required if name not in prepared]
    if missing:
        raise ValueError(f"Missing required tool argument(s): {', '.join(missing)}")

    for name, value in prepared.items():
        prop_schema = properties.get(name)
        if isinstance(prop_schema, Mapping):
            _validate_json_schema_type(name, value, prop_schema)
            enum = prop_schema.get("enum")
            if enum is not None and value not in enum:
                raise ValueError(f"Tool argument {name!r} must be one of: {', '.join(map(str, enum))}")

    return prepared


def _validate_json_schema_type(name: str, value: Any, schema: Mapping[str, Any]) -> None:
    expected = schema.get("type")
    if expected is None:
        return

    expected_types = expected if isinstance(expected, list) else [expected]
    if "null" in expected_types and value is None:
        return

    checks = {
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "object": lambda item: isinstance(item, Mapping),
        "array": lambda item: isinstance(item, list),
    }
    if any(checks[type_name](value) for type_name in expected_types if type_name in checks):
        return

    expected_text = " | ".join(str(type_name) for type_name in expected_types)
    raise ValueError(f"Tool argument {name!r} must be {expected_text}")
