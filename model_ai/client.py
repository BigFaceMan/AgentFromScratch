from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from .events import ModelEvent
from .result import ModelResult, ModelResultBuilder
from .types import ModelRequest


class ModelClient(Protocol):
    def stream(self, request: ModelRequest) -> Iterable[ModelEvent]:
        ...

    def complete(self, request: ModelRequest) -> ModelResult:
        ...


class StreamingModelClient:
    def stream(self, request: ModelRequest) -> Iterable[ModelEvent]:
        raise NotImplementedError

    def complete(self, request: ModelRequest) -> ModelResult:
        builder = ModelResultBuilder()
        for event in self.stream(request):
            builder.apply(event)
        return builder.build()
