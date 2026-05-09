from __future__ import annotations

import sys

from agent_core import (
    AgentEndEvent,
    AgentEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from model_ai.events import ErrorEvent, ReasoningDeltaEvent, TextDeltaEvent


class ConsoleRenderer:
    def __init__(self, *, show_reasoning: bool = False) -> None:
        self.show_reasoning = show_reasoning
        self._printed_text = False

    def handle(self, event: AgentEvent) -> None:
        if isinstance(event, MessageUpdateEvent):
            self._handle_message_update(event)
            return

        if isinstance(event, ToolExecutionStartEvent):
            self._ensure_newline()
            print(f"[tool:start] {event.tool_name} {event.args}", flush=True)
            return

        if isinstance(event, ToolExecutionEndEvent):
            status = "error" if event.is_error else "ok"
            print(f"[tool:end] {event.tool_name} {status}", flush=True)
            return

        if isinstance(event, AgentEndEvent):
            self._ensure_newline()

    def _handle_message_update(self, event: MessageUpdateEvent) -> None:
        model_event = event.model_event
        if isinstance(model_event, TextDeltaEvent):
            print(model_event.delta, end="", flush=True)
            self._printed_text = True
            return

        if isinstance(model_event, ReasoningDeltaEvent) and self.show_reasoning:
            print(model_event.delta, end="", file=sys.stderr, flush=True)
            return

        if isinstance(model_event, ErrorEvent):
            self._ensure_newline()
            print(f"[error] {model_event.error}", file=sys.stderr, flush=True)

    def _ensure_newline(self) -> None:
        if self._printed_text:
            print("", flush=True)
            self._printed_text = False
