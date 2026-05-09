from __future__ import annotations

import subprocess
from collections.abc import Mapping
from typing import Any

from agent_core import AgentTool, AgentToolResult, ToolExecutionContext

from .path_utils import truncate_text


class BashTool(AgentTool):
    def __init__(self, *, timeout_seconds: int = 30) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(
            name="bash",
            description="Run a shell command in the workspace and return stdout, stderr, and exit code.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "default": timeout_seconds},
                },
                "required": ["command"],
            },
        )

    def execute(
        self,
        tool_call_id: str,
        args: Mapping[str, Any],
        context: ToolExecutionContext,
        on_update=None,
    ) -> AgentToolResult:
        timeout = max(1, min(int(args.get("timeout_seconds", self.timeout_seconds)), 120))
        try:
            completed = subprocess.run(
                str(args["command"]),
                shell=True,
                cwd=context.cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            return AgentToolResult(
                content=truncate_text(f"Command timed out after {timeout}s\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"),
                details={"timeout_seconds": timeout},
                is_error=True,
            )

        output = (
            f"exit_code: {completed.returncode}\n"
            f"STDOUT:\n{completed.stdout or ''}\n"
            f"STDERR:\n{completed.stderr or ''}"
        )
        return AgentToolResult(
            content=truncate_text(output),
            details={"exit_code": completed.returncode},
            is_error=completed.returncode != 0,
        )
