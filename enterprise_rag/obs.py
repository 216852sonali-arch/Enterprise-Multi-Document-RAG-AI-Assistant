"""Structured JSON-lines logging tied to a request id (``rid``) + per-stage timing."""

from __future__ import annotations

import contextvars
import json
import logging
import math
import sys
import time
from contextlib import contextmanager
from typing import Any

rid_var: contextvars.ContextVar[str] = contextvars.ContextVar("rid", default="-")


def est_tokens(text: str) -> int:
    """Cheap, provider-independent token estimate (~4 characters per token)."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "rid": rid_var.get(),
            "msg": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if fields:
            payload.update(fields)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO", json_logs: bool = True) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JsonFormatter() if json_logs
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s rid=%(rid)s %(message)s", defaults={"rid": "-"})
    )
    root.handlers[:] = [handler]


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> None:
    logger.log(level, event, extra={"fields": {"event": event, **fields}})


@contextmanager
def stage(logger: logging.Logger, name: str, **fields: Any):  # type: ignore[no-untyped-def]
    """Time a pipeline stage; always emits one structured line, even on failure."""
    t0 = time.perf_counter()
    info: dict[str, Any] = {}
    try:
        yield info
    except Exception as exc:
        log_event(logger, "stage_failed", logging.ERROR, stage=name, error=str(exc)[:300],
                  ms=round((time.perf_counter() - t0) * 1000, 1), **fields, **info)
        raise
    else:
        log_event(logger, "stage", stage=name, ms=round((time.perf_counter() - t0) * 1000, 1), **fields, **info)
