from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from model_ai.client import ModelClient
from model_ai.types import ModelMessage

from .events import AgentEvent
from .tool import AgentTool


AgentEventListener = Callable[[AgentEvent], None]
ToolExecutionMode = Literal["sequential", "parallel"]


@dataclass(slots=True)
class AgentState:
    system_prompt: str
    model: str
    messages: list[ModelMessage] = field(default_factory=list)
    tools: list[AgentTool] = field(default_factory=list)
    is_streaming: bool = False
    pending_tool_calls: set[str] = field(default_factory=set)
    error_message: str | None = None


@dataclass(slots=True)
class AgentConfig:
    model_client: ModelClient
    model: str
    system_prompt: str = ""
    cwd: Path = field(default_factory=Path.cwd)
    tools: list[AgentTool] = field(default_factory=list)
    max_turns: int = 8
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    include_usage: bool = True
    tool_execution: ToolExecutionMode = "sequential"
