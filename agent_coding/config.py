from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CodingAgentConfig:
    cwd: Path = field(default_factory=Path.cwd)
    model: str = field(default_factory=lambda: os.environ.get("AGENT_MODEL", "deepseek-chat"))
    session_dir: Path | None = None
    max_turns: int = 8
    allow_bash: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None

    def resolved_session_dir(self) -> Path:
        return self.session_dir or (self.cwd / ".sessions")
