from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from agent_core import AgentTool, AgentToolResult, ToolExecutionContext

from .path_utils import resolve_workspace_path, truncate_text


class GrepTool(AgentTool):
    def __init__(self) -> None:
        super().__init__(
            name="grep",
            description="Search text files in the workspace with a regular expression.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "case_sensitive": {"type": "boolean", "default": True},
                    "max_matches": {"type": "integer", "default": 100},
                },
                "required": ["pattern"],
            },
        )

    def execute(
        self,
        tool_call_id: str,
        args: Mapping[str, Any],
        context: ToolExecutionContext,
        on_update=None,
    ) -> AgentToolResult:
        root = resolve_workspace_path(context.cwd, str(args.get("path", ".")))
        flags = 0 if bool(args.get("case_sensitive", True)) else re.IGNORECASE
        pattern = re.compile(str(args["pattern"]), flags)
        max_matches = max(1, min(int(args.get("max_matches", 100)), 500))

        files = [root] if root.is_file() else (path for path in root.rglob("*") if path.is_file())
        matches: list[str] = []
        for path in files:
            if ".git" in path.parts:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line_no, line in enumerate(lines, start=1):
                if pattern.search(line):
                    matches.append(f"{path.relative_to(context.cwd.resolve())}:{line_no}: {line}")
                    if len(matches) >= max_matches:
                        break
            if len(matches) >= max_matches:
                break

        content = "\n".join(matches) if matches else "(no matches)"
        return AgentToolResult(content=truncate_text(content), details={"count": len(matches)})
