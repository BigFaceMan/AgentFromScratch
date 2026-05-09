from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent_core import AgentTool, AgentToolResult, ToolExecutionContext

from .path_utils import resolve_workspace_path


class WriteFileTool(AgentTool):
    def __init__(self) -> None:
        super().__init__(
            name="write_file",
            description="Write a UTF-8 text file inside the workspace, creating parent directories when needed.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "content": {"type": "string", "description": "Full file content to write."},
                },
                "required": ["path", "content"],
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
        path.parent.mkdir(parents=True, exist_ok=True)
        content = str(args["content"])
        path.write_text(content, encoding="utf-8")
        return AgentToolResult(
            content=f"Wrote {len(content)} bytes to {path.relative_to(context.cwd.resolve())}",
            details={"path": str(path), "bytes": len(content)},
        )
