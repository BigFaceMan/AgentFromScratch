from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_core import AgentEvent


class JsonlSessionStore:
    def __init__(self, session_dir: Path, *, session_id: str | None = None) -> None:
        self.session_dir = session_dir
        self.session_id = session_id or uuid.uuid4().hex
        self.path = self.session_dir / f"{self.session_id}.jsonl"
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def append_event(self, event: AgentEvent) -> None:
        self.append_record("event", event)

    def append_record(self, record_type: str, payload: Any) -> None:
        record = {
            "id": uuid.uuid4().hex,
            "parent_id": None,
            "type": record_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "payload": to_jsonable(payload),
        }
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, BaseException):
        return {"type": value.__class__.__name__, "message": str(value)}

    if is_dataclass(value):
        return {field.name: to_jsonable(getattr(value, field.name)) for field in fields(value)}

    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [to_jsonable(item) for item in value]

    if hasattr(value, "__dict__"):
        return to_jsonable(vars(value))

    return repr(value)
