from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from agent_core import Agent, AgentConfig, AgentTool, AgentToolResult, ToolExecutionContext
from agent_core.events import ToolExecutionEndEvent
from model_ai.events import DoneEvent, ModelEvent, TextDeltaEvent, ToolCallDeltaEvent
from model_ai.result import ModelResult
from model_ai.types import ModelRequest, ToolMessage


class FakeModelClient:
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def stream(self, request: ModelRequest) -> Iterable[ModelEvent]:
        self.requests.append(request)
        if len(self.requests) == 1:
            yield ToolCallDeltaEvent(index=0, id="call_1", name="echo", arguments_delta='{"text":"hello"}')
            yield DoneEvent(finish_reason="tool_calls")
            return

        yield TextDeltaEvent("done")
        yield DoneEvent(finish_reason="stop")

    def complete(self, request: ModelRequest) -> ModelResult:
        raise NotImplementedError


class EchoTool(AgentTool):
    def __init__(self) -> None:
        super().__init__(
            name="echo",
            description="Echo text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        )

    def execute(
        self,
        tool_call_id: str,
        args: Mapping[str, Any],
        context: ToolExecutionContext,
        on_update=None,
    ) -> AgentToolResult:
        return AgentToolResult(content=f"echo: {args['text']}")


def test_agent_loop_executes_tool_and_continues() -> None:
    client = FakeModelClient()
    agent = Agent(AgentConfig(model_client=client, model="fake", tools=[EchoTool()]))

    events = list(agent.prompt("hi"))

    assert len(client.requests) == 2
    assert any(isinstance(event, ToolExecutionEndEvent) and not event.is_error for event in events)
    assert any(isinstance(message, ToolMessage) and message.content == "echo: hello" for message in agent.state.messages)
    assert client.requests[1].messages[-1].role == "tool"
