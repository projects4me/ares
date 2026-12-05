"""
How a collab failure ends a Clio request: the short Docassist reason (varchar 50) for each error code and
`stopped` reason of the agent intent contract §1.9.
"""

from typing import Optional, Tuple

from app.schemas import collab_errors as errors
from app.schemas.clio import DocassistStatus

NOT_SUPPORTED = "not_supported"
MODEL_ERROR = "model_error"
MODEL_NOT_FOUND = "model_not_found"
PROVIDER_NOT_SUPPORTED = "provider_not_supported"
PROTOCOL = "protocol"
NO_WRITER = "no_writer"
DOC_LOCKED = "doc_locked"
ACCESS_LOST = "access_lost"
DOC_BUSY = "doc_busy"

Ending = Tuple[DocassistStatus, str]

# The server's `stopped` reasons. A person or Gaia closing the request is a stop, not a failure.
STOPPED_REASONS = {
    "done": (DocassistStatus.STOPPED, "done"),
    "cancelled": (DocassistStatus.STOPPED, "cancelled"),
    "request_closed": (DocassistStatus.STOPPED, "request_closed"),
    "locked": (DocassistStatus.FAILED, DOC_LOCKED),
    "deleted": (DocassistStatus.FAILED, ACCESS_LOST),
    "access_lost": (DocassistStatus.FAILED, ACCESS_LOST),
    "failed": (DocassistStatus.FAILED, PROTOCOL),
    "disconnected": (DocassistStatus.FAILED, PROTOCOL),
    "schema_version": (DocassistStatus.FAILED, PROTOCOL),
}

REASONS_BY_ERROR = {
    errors.DocLocked: DOC_LOCKED,
    errors.NoWriter: NO_WRITER,
    errors.Forbidden: ACCESS_LOST,
    errors.Unauthenticated: ACCESS_LOST,
    errors.RequestMismatch: ACCESS_LOST,
    errors.TooManySessions: DOC_BUSY,
    errors.Stale: DOC_BUSY,
    errors.Conflict: DOC_BUSY,
    errors.LeaseConflict: DOC_BUSY,
}


def stopped_ending(reason: Optional[str]) -> Ending:
    return STOPPED_REASONS.get(reason or "", (DocassistStatus.FAILED, PROTOCOL))


def error_reason(error: Optional[BaseException]) -> str:
    for cls, reason in REASONS_BY_ERROR.items():
        if isinstance(error, cls):
            return reason
    return PROTOCOL


def closed_ending(error: errors.SessionClosed) -> Ending:
    """A closed session: its `stopped` reason when it had one, else the error that closed it."""
    if error.stopped_reason is not None:
        return stopped_ending(error.stopped_reason)
    return DocassistStatus.FAILED, error_reason(error.cause)
