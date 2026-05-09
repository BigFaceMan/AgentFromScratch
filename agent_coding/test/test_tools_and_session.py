from __future__ import annotations

from pathlib import Path

import pytest

from agent_coding.session import JsonlSessionStore
from agent_coding.tools.path_utils import resolve_workspace_path
from agent_core.events import AgentStartEvent


def test_workspace_path_cannot_escape_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_workspace_path(tmp_path, "../outside.txt")


def test_session_store_writes_jsonl_event(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    store.append_event(AgentStartEvent())

    content = store.path.read_text(encoding="utf-8")
    assert '"type": "event"' in content
    assert '"agent_start"' in content
