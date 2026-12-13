"""
Structured logging for Ares: every log record becomes one JSON line on stdout with the fields
ts, level, msg, service, logger and correlation_id (the current trace id, when there is one),
plus the record's extra fields and the traceback of a logged exception.

Secrets in the message, the extra fields, the traceback and the stack are redacted (redaction.py).
The existing logging.getLogger(__name__) calls keep working: install() only replaces the root
handler and lets uvicorn's loggers propagate to it.
"""

import json
import logging
import sys
from datetime import datetime, timezone

from app.telemetry import trace_context
from app.telemetry.redaction import REDACTED, is_denied, redact, redact_text

SERVICE = "ares"
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")

# The attributes every LogRecord has; anything else on a record came from extra={...}.
# uvicorn's color_message is its msg again with terminal colours.
_STANDARD_ATTRIBUTES = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message", "asctime", "color_message"}


class JsonFormatter(logging.Formatter):
    """Formats a log record as one JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "msg": redact_text(record.getMessage()),
            "service": SERVICE,
            "logger": record.name,
        }
        correlation_id = trace_context.correlation_id()
        if correlation_id:
            entry["correlation_id"] = correlation_id
        for name, value in record.__dict__.items():
            if name not in _STANDARD_ATTRIBUTES and name not in entry and not name.startswith("_"):
                entry[name] = REDACTED if is_denied(name) else redact(value)
        if record.exc_info:
            entry["exc"] = redact_text(self.formatException(record.exc_info))
        elif record.stack_info:
            entry["stack"] = redact_text(self.formatStack(record.stack_info))
        return json.dumps(entry, default=str, ensure_ascii=False, skipkeys=True)


def install(level: str = "info") -> None:
    """Log JSON lines to stdout from the root logger, and route uvicorn's loggers through it."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper() if level.upper() in logging.getLevelNamesMapping() else logging.INFO)
    for name in UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers = []
        uvicorn_logger.propagate = True
