from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ModelAIError(Exception):
    message: str
    provider: str | None = None
    status_code: int | None = None
    body: Any | None = None
    original: BaseException | None = None

    def __str__(self) -> str:
        prefix = f"{self.provider}: " if self.provider else ""
        status = f" [{self.status_code}]" if self.status_code else ""
        return f"{prefix}{self.message}{status}"

    @classmethod
    def from_exception(cls, exc: BaseException, *, provider: str | None = None) -> "ModelAIError":
        status_code = getattr(exc, "status_code", None)
        body = getattr(exc, "body", None)
        response = getattr(exc, "response", None)
        if body is None and response is not None:
            try:
                body = response.text
            except Exception:
                body = None

        return cls(
            message=str(exc) or exc.__class__.__name__,
            provider=provider,
            status_code=status_code,
            body=body,
            original=exc,
        )
