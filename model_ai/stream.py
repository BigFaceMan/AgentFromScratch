from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Iterator
from queue import Queue
from typing import Any

from .errors import ModelAIError
from .events import DoneEvent, ErrorEvent, ModelEvent


_SENTINEL = object()
Producer = Callable[[threading.Event], Iterable[ModelEvent]]


class QueueModelStream:
    def __init__(self, producer: Producer, *, provider: str | None = None, max_queue_size: int = 0) -> None:
        self._producer = producer
        self._provider = provider
        self._queue: Queue[ModelEvent | object] = Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False

    def __iter__(self) -> Iterator[ModelEvent]:
        self._start()
        try:
            while True:
                item = self._queue.get()
                if item is _SENTINEL:
                    break

                event = item
                yield event

                if isinstance(event, (DoneEvent, ErrorEvent)):
                    break
        finally:
            self.close()

    def close(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1)

    def _start(self) -> None:
        if self._started:
            return

        self._started = True
        self._thread = threading.Thread(target=self._run, name="model-ai-stream", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for event in self._producer(self._stop_event):
                if self._stop_event.is_set():
                    break
                self._queue.put(event)
                if isinstance(event, (DoneEvent, ErrorEvent)):
                    break
        except BaseException as exc:
            error = exc if isinstance(exc, ModelAIError) else ModelAIError.from_exception(exc, provider=self._provider)
            self._queue.put(ErrorEvent(error=error))
        finally:
            self._queue.put(_SENTINEL)

    def __enter__(self) -> "QueueModelStream":
        self._start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
