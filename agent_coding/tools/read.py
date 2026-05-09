from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent_core import AgentTool, AgentToolResult, ToolExecutionContext

from .path_utils import resolve_workspace_path, truncate_text


class ReadFileTool(AgentTool):
    def __init__(self) -> None:
        super().__init__(
            name="read_file",
            description="Read a UTF-8 text file from the workspace. Supports optional 1-based start_line and limit.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "start_line": {"type": "integer", "default": 1},
                    "limit": {"type": "integer", "default": 400},
                },
                "required": ["path"],
            },
        )

    def execute(
        self,
        tool_call_id: str,
        args: Mapping[str, Any],
        context: ToolExecutionContext,
        on_update=None,
    ) -> AgentToolResult:
        path = resolve_workspace_path(context.cwd, str(args["path"]))
        if not path.exists():
            raise FileNotFoundError(f"File not found: {args['path']}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {args['path']}")

        start_line = max(1, int(args.get("start_line", 1)))
        limit = max(1, min(int(args.get("limit", 400)), 2000))
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = lines[start_line - 1 : start_line - 1 + limit]
        numbered = "\n".join(f"{line_no:>5} | {line}" for line_no, line in enumerate(selected, start=start_line))
        content = truncate_text(numbered)
        return AgentToolResult(
            content=f"File: {path.relative_to(context.cwd.resolve())}\n{content}",
            details={"path": str(path), "start_line": start_line, "line_count": len(selected)},
        )
