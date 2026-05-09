from __future__ import annotations

import os
import threading
from collections.abc import Iterable
from typing import Any

from openai import OpenAI

from ..client import StreamingModelClient
from ..events import DoneEvent, ModelEvent, ReasoningDeltaEvent, TextDeltaEvent, ToolCallDeltaEvent, UsageEvent
from ..stream import QueueModelStream
from ..types import AssistantMessage, ModelMessage, ModelRequest, SystemMessage, ToolMessage, Usage, UserMessage


class DeepSeekModelClient(StreamingModelClient):
    provider = "deepseek"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        timeout: float = 60,
        max_retries: int = 0,
        client: OpenAI | None = None,
    ) -> None:
        self._client = client or OpenAI(
            api_key=api_key or os.environ.get("DEEPSEEK_API_KEY"),
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    def stream(self, request: ModelRequest) -> QueueModelStream:
        return QueueModelStream(lambda stop_event: self._produce(request, stop_event), provider=self.provider)

    def _produce(self, request: ModelRequest, stop_event: threading.Event) -> Iterable[ModelEvent]:
        payload = self._to_payload(request)
        response = self._client.chat.completions.create(**payload)
        finish_reason: str | None = None

        try:
            for chunk in response:
                if stop_event.is_set():
                    break

                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    yield UsageEvent(usage=self._to_usage(usage))

                for choice in chunk.choices:
                    delta = choice.delta

                    reasoning_content = getattr(delta, "reasoning_content", None)
                    if reasoning_content:
                        yield ReasoningDeltaEvent(delta=reasoning_content)

                    content = getattr(delta, "content", None)
                    if content:
                        yield TextDeltaEvent(delta=content)

                    tool_calls = getattr(delta, "tool_calls", None) or []
                    for tool_call in tool_calls:
                        function = getattr(tool_call, "function", None)
                        yield ToolCallDeltaEvent(
                            index=getattr(tool_call, "index", 0) or 0,
                            id=getattr(tool_call, "id", None),
                            name=getattr(function, "name", None) if function else None,
                            arguments_delta=getattr(function, "arguments", None) if function else None,
                        )

                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
        finally:
            close = getattr(response, "close", None)
            if stop_event.is_set() and callable(close):
                close()

        yield DoneEvent(finish_reason=finish_reason)

    def _to_payload(self, request: ModelRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})

        for message in request.messages:
            messages.append(self._to_message_payload(message))

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "stream": True,
        }

        if request.tools:
            payload["tools"] = [tool.to_openai_tool() for tool in request.tools]

        if request.temperature is not None:
            payload["temperature"] = request.temperature

        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort

        if request.include_usage:
            payload["stream_options"] = {"include_usage": True}

        if request.extra_body:
            payload["extra_body"] = dict(request.extra_body)

        return payload

    def _to_message_payload(self, message: ModelMessage) -> dict[str, Any]:
        if isinstance(message, (SystemMessage, UserMessage)):
            return {"role": message.role, "content": message.content}

        if isinstance(message, AssistantMessage):
            payload: dict[str, Any] = {"role": message.role, "content": message.content}
            if message.tool_calls:
                payload["tool_calls"] = [tool_call.to_openai_tool_call() for tool_call in message.tool_calls]
            return payload

        if isinstance(message, ToolMessage):
            return {
                "role": message.role,
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }

        raise TypeError(f"Unsupported message type: {type(message)!r}")

    def _to_usage(self, usage: Any) -> Usage:
        return Usage(
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            raw=usage,
        )
