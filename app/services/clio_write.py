"""
Sends one write to the doc, and once more when the doc moved under it.

On `stale`, `conflict` or `lease_conflict` the write waits (bounded) for the next feed update, is rebuilt
from the fresh view and is sent one more time. A second refusal gives up with doc_busy: Clio never tries a
third time, so it doesn't fight a person who is typing.
"""

import asyncio
import logging
from typing import Awaitable, Callable, TypeVar

from app.schemas import collab_errors as errors
from app.schemas.collab_doc_view import DocView
from app.services.clio_endings import DOC_BUSY
from app.services.clio_ports import ClioPipelineError
from app.services.collab_ports import CollabSession

logger = logging.getLogger(__name__)

RETRYABLE = (errors.Stale, errors.Conflict, errors.LeaseConflict)

T = TypeVar("T")


async def write_with_retry(session: CollabSession, send: Callable[[DocView], Awaitable[T]],
                           wait_seconds: float) -> T:
    """send(view) builds the write from the view it is given and sends it. Raises ClioPipelineError(doc_busy)
    when the doc refused it twice; any other error goes up as it is."""
    try:
        return await send(session.view)
    except RETRYABLE as first:
        logger.info("collab write refused (%s); retrying once on the next feed update", first.code)
    try:
        await session.wait_for_update(timeout=wait_seconds)
    except asyncio.TimeoutError:
        pass  # nothing moved; the one retry still goes out, on the view as it is
    try:
        return await send(session.view)
    except RETRYABLE as second:
        logger.info("collab write refused again (%s); giving up", second.code)
        raise ClioPipelineError(DOC_BUSY) from None
