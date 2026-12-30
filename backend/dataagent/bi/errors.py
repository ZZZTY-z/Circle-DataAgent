from __future__ import annotations

from typing import Any


class BIError(Exception):
    """Typed, JSON-serialisable failure of the local BI boundary."""

    def __init__(self, code: str, message: str, *, status: int = 422, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = details or {}

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.details}
