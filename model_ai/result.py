from __future__ import annotations

from dataclasses import dataclass, field

from .errors import ModelAIError
from .events import (
    DoneEvent,
    ErrorEvent,
    ModelEvent,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    UsageEvent,
)
from .types import ToolCall, Usage


@dataclass(slots=True)
class ModelResult:
    content: str
    reasoning_content: str
    tool_calls: list[ToolCall]
    usage: Usage | None = None
    finish_reason: str | None = None
    events: list[ModelEvent] = field(default_factory=list)


class ModelResultBuilder:
    def __init__(self, *, keep_events: bool = False) -> None:
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.usage: Usage | None = None
        self.finish_reason: str | None = None
        self.error: ModelAIError | None = None
        self.events: list[ModelEvent] = []
        self.keep_events = keep_events
        self._tool_call_parts: dict[int, dict[str, str]] = {}

    def apply(self, event: ModelEvent) -> None:
        if self.keep_events:
            self.events.append(event)

        if isinstance(event, TextDeltaEvent):
            self.content_parts.append(event.delta)
            return

        if isinstance(event, ReasoningDeltaEvent):
            self.reasoning_parts.append(event.delta)
            return

        if isinstance(event, ToolCallDeltaEvent):
            part = self._tool_call_parts.setdefault(event.index, {"id": "", "name": "", "arguments": ""})
            if event.id:
                part["id"] = event.id
            if event.name:
                part["name"] = event.name
            if event.arguments_delta:
                part["arguments"] += event.arguments_delta
            return

        if isinstance(event, UsageEvent):
            self.usage = event.usage
            return

        if isinstance(event, DoneEvent):
            self.finish_reason = event.finish_reason
            return

        if isinstance(event, ErrorEvent):
            self.error = event.error

    def build(self, *, raise_on_error: bool = True) -> ModelResult:
        if self.error and raise_on_error:
            raise self.error

        tool_calls = [
            ToolCall(
                id=part["id"],
                name=part["name"],
                arguments=part["arguments"],
            )
            for _, part in sorted(self._tool_call_parts.items())
        ]

        return ModelResult(
            content="".join(self.content_parts),
            reasoning_content="".join(self.reasoning_parts),
            tool_calls=tool_calls,
            usage=self.usage,
            finish_reason=self.finish_reason,
            events=list(self.events),
        )
