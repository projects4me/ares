"""
W3C trace context for Ares: continue the traceparent a caller sends (Gaia), or start a new
trace, and give Ares' own outbound calls a child traceparent.

The current trace lives in a context variable, so each request (and every task it starts)
sees its own. The correlation id people see in logs and on responses is the 32-hex trace id,
the same as Gaia's (core/libs/telemetry/TraceContext.php).

See https://www.w3.org/TR/trace-context/#traceparent-header
"""

import re
import secrets
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Dict, Optional

VERSION = "00"
SAMPLED = "01"
HEADER = "traceparent"
_PATTERN = re.compile(r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(-.*)?$")

_current: ContextVar[Optional["TraceContext"]] = ContextVar("ares_trace_context", default=None)


@dataclass(frozen=True)
class TraceContext:
    """One service span: the trace it belongs to, its own span id and the caller's."""

    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    flags: str

    @classmethod
    def from_traceparent(cls, traceparent: Optional[str]) -> "TraceContext":
        """Continue the trace of a traceparent header, or start a new trace when it is missing or invalid."""
        parsed = _parse(traceparent)
        if parsed is None:
            return cls.start()
        trace_id, parent_span_id, flags = parsed
        return cls(trace_id, _random_hex(8), parent_span_id, flags)

    @classmethod
    def start(cls) -> "TraceContext":
        """A new trace, sampled."""
        return cls(_random_hex(16), _random_hex(8), None, SAMPLED)

    @property
    def correlation_id(self) -> str:
        return self.trace_id

    def traceparent(self) -> str:
        """The traceparent of this service's span."""
        return _render(self.trace_id, self.span_id, self.flags)

    def child_traceparent(self) -> str:
        """A traceparent for an outbound call: the same trace and flags, a new span id."""
        return _render(self.trace_id, _random_hex(8), self.flags)


def is_valid(traceparent: Optional[str]) -> bool:
    return _parse(traceparent) is not None


def current() -> Optional[TraceContext]:
    """The trace of the work running now, or None outside a request."""
    return _current.get()


def activate(context: TraceContext) -> Token:
    """Make context the current trace; pass the token to deactivate when the work ends."""
    return _current.set(context)


def deactivate(token: Token) -> None:
    _current.reset(token)


def correlation_id() -> Optional[str]:
    context = _current.get()
    return context.correlation_id if context else None


def outbound_headers() -> Dict[str, str]:
    """The headers that carry the current trace to another service: a child traceparent, or none outside a trace."""
    context = _current.get()
    return {HEADER: context.child_traceparent()} if context else {}


def _parse(traceparent: Optional[str]):
    if not traceparent:
        return None
    match = _PATTERN.match(traceparent.strip())
    if not match:
        return None
    version, trace_id, span_id, flags, rest = match.groups()
    # Version ff is invalid; version 00 has exactly four fields; a higher version may append
    # more fields, and its first four are read as version 00 (W3C trace context, 3.2.4).
    if version == "ff" or (version == VERSION and rest):
        return None
    # All-zero ids are invalid (W3C trace context, 3.2.2.3 and 3.2.2.4).
    if _is_zero(trace_id) or _is_zero(span_id):
        return None
    return trace_id, span_id, flags


def _render(trace_id: str, span_id: str, flags: str) -> str:
    return f"{VERSION}-{trace_id}-{span_id}-{flags}"


def _random_hex(n_bytes: int) -> str:
    while True:
        value = secrets.token_hex(n_bytes)
        if not _is_zero(value):
            return value


def _is_zero(value: str) -> bool:
    return value.strip("0") == ""
