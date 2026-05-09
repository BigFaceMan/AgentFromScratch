from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent_core import AgentTool, AgentToolResult, ToolExecutionContext

from .path_utils import resolve_workspace_path


class ListFilesTool(AgentTool):
    def __init__(self) -> None:
        super().__init__(
            name="list_files",
            description="List files and directories inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "recursive": {"type": "boolean", "default": False},
                    "limit": {"type": "integer", "default": 200},
                },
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
        if not root.exists():
            raise FileNotFoundError(f"Path not found: {args.get('path', '.')}")

        recursive = bool(args.get("recursive", False))
        limit = max(1, min(int(args.get("limit", 200)), 1000))
        paths = root.rglob("*") if recursive else root.iterdir()

        entries: list[str] = []
        for path in paths:
            if len(entries) >= limit:
                break
            if ".git" in path.parts:
                continue
            suffix = "/" if path.is_dir() else ""
            entries.append(f"{path.relative_to(context.cwd.resolve())}{suffix}")

        entries.sort()
        content = "\n".join(entries) if entries else "(empty)"
        return AgentToolResult(content=content, details={"path": str(root), "count": len(entries)})
