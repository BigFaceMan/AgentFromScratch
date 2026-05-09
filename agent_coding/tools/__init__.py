from __future__ import annotations

from agent_core import AgentTool

from .bash import BashTool
from .edit import EditFileTool
from .grep import GrepTool
from .list_files import ListFilesTool
from .read import ReadFileTool
from .write import WriteFileTool


def default_coding_tools(*, allow_bash: bool = False) -> list[AgentTool]:
    tools: list[AgentTool] = [
        ReadFileTool(),
        ListFilesTool(),
        GrepTool(),
        WriteFileTool(),
        EditFileTool(),
    ]
    if allow_bash:
        tools.append(BashTool())
    return tools


__all__ = [
    "BashTool",
    "EditFileTool",
    "GrepTool",
    "ListFilesTool",
    "ReadFileTool",
    "WriteFileTool",
    "default_coding_tools",
]
