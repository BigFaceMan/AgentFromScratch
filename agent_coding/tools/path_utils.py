from __future__ import annotations

from pathlib import Path


def resolve_workspace_path(cwd: Path, path: str | None = None) -> Path:
    root = cwd.resolve()
    target = root if not path else (root / path).resolve()
    if target != root and not target.is_relative_to(root):
        raise ValueError(f"Path escapes workspace: {path}")
    return target


def truncate_text(text: str, limit: int = 20000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n[truncated {len(text) - limit} chars]"
