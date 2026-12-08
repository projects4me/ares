"""
The errors of the collab server's agent intent API (hermes collab/docs/agent-intents-contract.md §1.9),
one class per error code, and the close codes a session ends with.

The gateway (adapters.collab_intents) raises them; the Clio services catch them through the port
(services.collab_ports), so they live outside both. Messages and details come from the server and
never hold a token or doc content; the gateway never logs them beyond the code.
"""

from typing import Dict, List, Optional, Type


class CollabError(Exception):
    """An `error` frame from the collab server, or a refusal the client made before sending.

    close_code is the WebSocket close code the error ended the session with (None while it stays open)."""

    code = "internal"

    def __init__(self, message: str = "", details: Optional[dict] = None, close_code: Optional[int] = None):
        super().__init__(message or self.code)
        self.message = message or self.code
        self.details = details or {}
        self.close_code = close_code

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r}, close_code={self.close_code!r})"


class BadMessage(CollabError):
    code = "bad_message"


class ProtocolVersionMismatch(CollabError):
    code = "protocol_version"


class SchemaVersionMismatch(CollabError):
    code = "schema_version"


class Unauthenticated(CollabError):
    code = "unauthenticated"


class Forbidden(CollabError):
    code = "forbidden"


class RequestMismatch(CollabError):
    code = "request_mismatch"


class DocLocked(CollabError):
    code = "doc_locked"


class NoWriter(CollabError):
    code = "no_writer"


class TooManySessions(CollabError):
    code = "too_many_sessions"


class AiModeRefused(CollabError):
    """An observe `hello` on a doc whose aiMode is not a proactive one (§1.12); details.aiMode says which."""

    code = "ai_mode"

    @property
    def ai_mode(self) -> Optional[str]:
        return self.details.get("aiMode")


class ReadOnly(CollabError):
    """A write from an observe session (§1.12)."""

    code = "read_only"


class Stale(CollabError):
    """The read set no longer matches; changed names the blocks to read again."""

    code = "stale"

    @property
    def changed(self) -> List[str]:
        return list(self.details.get("changed") or [])


class UnknownBlock(CollabError):
    code = "unknown_block"


class Conflict(CollabError):
    code = "conflict"

    @property
    def suggestion_id(self) -> Optional[str]:
        return self.details.get("suggestionId")


class LeaseConflict(CollabError):
    code = "lease_conflict"

    @property
    def held_by(self) -> Optional[str]:
        return self.details.get("heldBy")


class InvalidContent(CollabError):
    code = "invalid_content"


class TooLarge(CollabError):
    code = "too_large"


class TooManyPending(CollabError):
    code = "too_many_pending"


class RateLimited(CollabError):
    code = "rate_limited"

    @property
    def retry_after_ms(self) -> Optional[int]:
        return self.details.get("retryAfterMs")


class NotFound(CollabError):
    code = "not_found"


class CheckpointFailed(CollabError):
    code = "checkpoint_failed"


class InternalError(CollabError):
    code = "internal"


class SessionClosed(CollabError):
    """The session is closed: a request was pending when the socket closed, or was made after.

    cause is the error that ended it when the server sent one (an `error` frame without a ref, or
    the error the close code stands for); stopped_reason is the `stopped` reason when one came."""

    code = "closed"

    def __init__(self, close_code: Optional[int], reason: str = "", cause: Optional[CollabError] = None,
                 stopped_reason: Optional[str] = None):
        super().__init__(reason or "The collab session is closed", close_code=close_code)
        self.cause = cause
        self.stopped_reason = stopped_reason


ERRORS_BY_CODE: Dict[str, Type[CollabError]] = {
    cls.code: cls for cls in (
        BadMessage, ProtocolVersionMismatch, SchemaVersionMismatch, Unauthenticated, Forbidden, RequestMismatch,
        DocLocked, NoWriter, TooManySessions, AiModeRefused, ReadOnly, Stale, UnknownBlock, Conflict, LeaseConflict,
        InvalidContent, TooLarge, TooManyPending, RateLimited, NotFound, CheckpointFailed, InternalError,
    )
}

# What a close code means when the server closed without an error frame (§1.1, §1.9). 4409 and 4429 each
# stand for two codes; the error frame before the close, when there is one, names which.
ERRORS_BY_CLOSE_CODE: Dict[int, Type[CollabError]] = {
    4400: BadMessage,
    4401: Unauthenticated,
    4403: Forbidden,
    4409: ProtocolVersionMismatch,
    4429: TooManySessions,
    4503: CheckpointFailed,
    1009: TooLarge,
    1011: InternalError,
}


def error_from_frame(frame: dict, close_code: Optional[int] = None) -> CollabError:
    """The typed error of an `error` frame; an unknown code is an InternalError keeping the code in details."""
    code = frame.get("code")
    details = frame.get("details") if isinstance(frame.get("details"), dict) else {}
    cls = ERRORS_BY_CODE.get(code)
    if cls is None:
        details = {**details, "code": code}
        cls = InternalError
    return cls(str(frame.get("message") or ""), details, close_code)


def error_from_close(close_code: Optional[int], reason: str = "") -> Optional[CollabError]:
    """The error a close code stands for, None for a normal close (1000, 1001) or an unknown code."""
    cls = ERRORS_BY_CLOSE_CODE.get(close_code)
    return cls(reason, close_code=close_code) if cls else None
