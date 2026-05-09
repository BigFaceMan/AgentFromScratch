from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent_core import AgentTool, AgentToolResult, ToolExecutionContext

from .path_utils import resolve_workspace_path


class EditFileTool(AgentTool):
    def __init__(self) -> None:
        super().__init__(
            name="edit_file",
            description="Edit a UTF-8 text file by replacing an exact old string with a new string.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "old": {"type": "string", "description": "Exact text to replace."},
                    "new": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "default": False},
                },
                "required": ["path", "old", "new"],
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
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {args['path']}")

        old = str(args["old"])
        new = str(args["new"])
        if old == "":
            raise ValueError("old must not be empty")

        text = path.read_text(encoding="utf-8", errors="replace")
        count = text.count(old)
        if count == 0:
            raise ValueError("old text was not found")

        replace_all = bool(args.get("replace_all", False))
        next_text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        path.write_text(next_text, encoding="utf-8")
        replaced = count if replace_all else 1
        return AgentToolResult(
            content=f"Edited {path.relative_to(context.cwd.resolve())}; replacements: {replaced}",
            details={"path": str(path), "replacements": replaced},
        )
