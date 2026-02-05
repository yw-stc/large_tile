from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Mapping


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
        }
        # Attach extra structured fields if present
        extra = getattr(record, "extra", None)
        if isinstance(extra, Mapping):
            payload.update(extra)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("tile_pipeline")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # avoid duplicate handlers in notebooks
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)

    return logger


@dataclass(frozen=True)
class LogEvent:
    """
    Convenience wrapper for consistent structured events.
    """
    event: str
    fields: Mapping[str, Any]

    def to_extra(self) -> dict[str, Any]:
        return {"event": self.event, **self.fields}
