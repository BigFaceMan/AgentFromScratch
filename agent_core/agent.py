from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from model_ai.events import DoneEvent, ErrorEvent
from model_ai.result import ModelResultBuilder
from model_ai.types import AssistantMessage, ModelMessage, ModelRequest, ToolCall, ToolMessage, UserMessage

from .events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from .tool import AgentTool, AgentToolResult, ToolExecutionContext, parse_tool_arguments, validate_tool_arguments
from .types import AgentConfig, AgentEventListener, AgentState


class Agent:
    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.state = AgentState(
            system_prompt=config.system_prompt,
            model=config.model,
            tools=list(config.tools),
        )
        self._listeners: list[AgentEventListener] = []

    def subscribe(self, listener: AgentEventListener) -> Callable[[], None]:
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def prompt(self, text: str) -> Iterable[AgentEvent]:
        return self.prompt_messages([UserMessage(text)])

    def prompt_messages(self, messages: list[ModelMessage]) -> Iterable[AgentEvent]:
        if self.state.is_streaming:
            raise RuntimeError("Agent is already processing a prompt")
        return self._run(messages)

    def continue_run(self) -> Iterable[AgentEvent]:
        if self.state.is_streaming:
            raise RuntimeError("Agent is already processing a prompt")
        if not self.state.messages:
            raise RuntimeError("No messages to continue from")
        if isinstance(self.state.messages[-1], AssistantMessage):
            raise RuntimeError("Cannot continue from an assistant message")
        return self._run([])

    def reset(self) -> None:
        self.state.messages = []
        self.state.pending_tool_calls = set()
        self.state.error_message = None

    def _run(self, prompt_messages: list[ModelMessage]) -> Iterable[AgentEvent]:
        self.state.is_streaming = True
        self.state.error_message = None
        try:
            yield self._emit(AgentStartEvent())

            for message in prompt_messages:
                self.state.messages.append(message)
                yield self._emit(MessageStartEvent(message=message))
                yield self._emit(MessageEndEvent(message=message))

            turn_index = 0
            should_continue = True
            while should_continue and turn_index < self.config.max_turns:
                turn_index += 1
                yield self._emit(TurnStartEvent(turn_index=turn_index))

                assistant_message = yield from self._stream_assistant_message(turn_index)
                if self.state.error_message:
                    yield self._emit(TurnEndEvent(turn_index=turn_index, message=assistant_message))
                    break

                tool_calls = list(assistant_message.tool_calls)
                if not tool_calls:
                    yield self._emit(TurnEndEvent(turn_index=turn_index, message=assistant_message))
                    break

                tool_result_messages: list[ToolMessage] = []
                tool_results: list[AgentToolResult] = []
                for index, tool_call in enumerate(tool_calls):
                    normalized_call = _normalize_tool_call_id(tool_call, turn_index, index)
                    result_message, result = yield from self._execute_tool_call(normalized_call)
                    self.state.messages.append(result_message)
                    tool_result_messages.append(result_message)
                    tool_results.append(result)
                    yield self._emit(MessageStartEvent(message=result_message))
                    yield self._emit(MessageEndEvent(message=result_message))

                yield self._emit(
                    TurnEndEvent(
                        turn_index=turn_index,
                        message=assistant_message,
                        tool_results=tuple(tool_result_messages),
                    )
                )
                should_continue = not tool_results or not all(result.terminate for result in tool_results)

            if turn_index >= self.config.max_turns and should_continue:
                self.state.error_message = f"Stopped after max_turns={self.config.max_turns}"

            yield self._emit(AgentEndEvent(messages=tuple(self.state.messages)))
        finally:
            self.state.is_streaming = False
            self.state.pending_tool_calls = set()

    def _stream_assistant_message(self, turn_index: int) -> Iterable[AgentEvent | AssistantMessage]:
        builder = ModelResultBuilder()
        partial = AssistantMessage(content="")
        yield self._emit(MessageStartEvent(message=partial))

        request = ModelRequest(
            model=self.state.model,
            system=self.state.system_prompt,
            messages=tuple(self.state.messages),
            tools=tuple(tool.spec() for tool in self.state.tools),
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            reasoning_effort=self.config.reasoning_effort,
            include_usage=self.config.include_usage,
        )

        for model_event in self.config.model_client.stream(request):
            builder.apply(model_event)
            result = builder.build(raise_on_error=False)
            partial = AssistantMessage(content=result.content or "", tool_calls=tuple(result.tool_calls))
            if isinstance(model_event, ErrorEvent):
                self.state.error_message = str(model_event.error)
            yield self._emit(MessageUpdateEvent(message=partial, model_event=model_event))
            if isinstance(model_event, (DoneEvent, ErrorEvent)):
                break

        result = builder.build(raise_on_error=False)
        final_tool_calls = tuple(
            _normalize_tool_call_id(call, turn_index, index) for index, call in enumerate(result.tool_calls)
        )
        final = AssistantMessage(
            content=result.content if result.content else None,
            tool_calls=final_tool_calls,
        )
        self.state.messages.append(final)
        yield self._emit(MessageEndEvent(message=final))
        return final

    def _execute_tool_call(self, tool_call: ToolCall) -> Iterable[AgentEvent | tuple[ToolMessage, AgentToolResult]]:
        tool = self._find_tool(tool_call.name)
        args: dict[str, Any] = {}
        tool_call_id = tool_call.id

        if tool is None:
            result = AgentToolResult(content=f"Tool {tool_call.name!r} not found", is_error=True)
            yield self._emit(ToolExecutionStartEvent(tool_call_id=tool_call_id, tool_name=tool_call.name, args=args))
            yield self._emit(
                ToolExecutionEndEvent(
                    tool_call_id=tool_call_id,
                    tool_name=tool_call.name,
                    result=result,
                    is_error=True,
                )
            )
            return ToolMessage(tool_call_id=tool_call_id, content=result.content), result

        try:
            args = validate_tool_arguments(tool, parse_tool_arguments(tool_call.arguments))
        except Exception as exc:
            result = AgentToolResult(content=str(exc), is_error=True)
            yield self._emit(ToolExecutionStartEvent(tool_call_id=tool_call_id, tool_name=tool_call.name, args=args))
            yield self._emit(
                ToolExecutionEndEvent(
                    tool_call_id=tool_call_id,
                    tool_name=tool_call.name,
                    result=result,
                    is_error=True,
                )
            )
            return ToolMessage(tool_call_id=tool_call_id, content=result.content), result

        yield self._emit(ToolExecutionStartEvent(tool_call_id=tool_call_id, tool_name=tool.name, args=args))
        self.state.pending_tool_calls = set(self.state.pending_tool_calls) | {tool_call_id}
        update_events: list[AgentEvent] = []
        try:
            context = ToolExecutionContext(cwd=self.config.cwd)

            def on_update(partial_result: AgentToolResult) -> None:
                update_events.append(
                    self._emit(
                        ToolExecutionUpdateEvent(
                            tool_call_id=tool_call_id,
                            tool_name=tool.name,
                            args=args,
                            partial_result=partial_result,
                        )
                    )
                )

            result = tool.execute(tool_call_id, args, context, on_update)
        except Exception as exc:
            result = AgentToolResult(content=str(exc), is_error=True)
        finally:
            self.state.pending_tool_calls = set(self.state.pending_tool_calls) - {tool_call_id}

        for update_event in update_events:
            yield update_event

        yield self._emit(
            ToolExecutionEndEvent(
                tool_call_id=tool_call_id,
                tool_name=tool.name,
                result=result,
                is_error=result.is_error,
            )
        )
        return ToolMessage(tool_call_id=tool_call_id, content=result.content), result

    def _find_tool(self, name: str) -> AgentTool | None:
        for tool in self.state.tools:
            if tool.name == name:
                return tool
        return None

    def _emit(self, event: AgentEvent) -> AgentEvent:
        for listener in list(self._listeners):
            listener(event)
        return event

def _normalize_tool_call_id(tool_call: ToolCall, turn_index: int, index: int) -> ToolCall:
    if tool_call.id:
        return tool_call
    return ToolCall(
        id=f"call_{turn_index}_{index}",
        name=tool_call.name,
        arguments=tool_call.arguments,
        type=tool_call.type,
    )
