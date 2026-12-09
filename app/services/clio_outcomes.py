"""
Sends the outcome of a proactive suggestion to Mnemosyne's learn (Clio D-006): accepted, edited (with the text the
person kept), rejected or expired. Gaia already records the decision itself (collab writes docassistdecision), so
nothing goes to Gaia.

The payload is {suggestionId, projectId, docId, mode, outcome, grounded, suggested, kept}. `suggested` is the text
Clio wrote. `kept` is the same text for accepted, empty for rejected and expired, and for edited the plain text of
the suggestion's blocks once they settle in the doc feed (unchanged for a short window; Clio never diffs the doc
itself). An edit that left the text as suggested is sent as accepted, and an edit whose blocks cannot be read is
dropped, because learn refuses both shapes.

A second decision event on the same suggestion (the one carrying a reason) is not an outcome: the handler stops
reading at the first. A suggestion rejected while Clio is still streaming sends no outcome (there is no complete
text yet). An edited outcome relies on the edit having reached the feed when the decision arrives; the settle window
only covers it still changing. Mnemosyne off, a refusal or an error drops the outcome, logged by type only; the run is never
affected. Suggested and kept text are never logged.
"""

import asyncio
import logging
import re
import time
from typing import Callable, Optional, Sequence

from app.services.clio_proactive_writer import Written
from app.services.clio_work import ClioWork
from app.services.knowledge_ports import OutcomeSink

logger = logging.getLogger(__name__)

MODE = "proactive"
ACCEPTED, EDITED, REJECTED, EXPIRED = "accepted", "edited", "rejected", "expired"
KNOWN = (ACCEPTED, EDITED, REJECTED, EXPIRED)
SETTLE_SECONDS = 0.5   # how long the suggestion's blocks must stay unchanged in the feed
SETTLE_MAX_SECONDS = 3.0
POLL_SECONDS = 0.05


_MARKER = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", re.MULTILINE)


def _plain(text: str) -> str:
    """Text without list markers and with whitespace collapsed, so the suggestion (written with markers) and the
    blocks' plain text compare as equal when nothing was changed."""
    return " ".join(_MARKER.sub("", text).split())


class ClioOutcomes:
    def __init__(self, sink: OutcomeSink, settle_seconds: float = SETTLE_SECONDS,
                 settle_max_seconds: float = SETTLE_MAX_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._sink = sink
        self._settle = settle_seconds
        self._settle_max = settle_max_seconds
        self._clock = clock

    async def report(self, work: ClioWork, suggestion_id: str, written: Written, state: Optional[str]) -> None:
        """state is the person's decision, "expired" from the server, or None when Clio's own deadline passed.
        Never raises (cancellation excepted)."""
        outcome = EXPIRED if state is None else state
        if outcome not in KNOWN:
            logger.info("Clio request %s: a decision of unknown state is not sent to learn", work.request.requestId)
            return
        if not written.text:
            logger.info("Clio request %s: no suggestion text, so no outcome is sent", work.request.requestId)
            return
        kept = ""
        if outcome == ACCEPTED:
            kept = written.text
        elif outcome == EDITED:
            kept = await self._kept(work, written.block_ids)
            if not kept:
                logger.info("Clio request %s: the edited text could not be read; the outcome is dropped",
                            work.request.requestId)
                return
            if _plain(kept) == _plain(written.text):
                outcome = ACCEPTED
        request = work.request
        payload = {"suggestionId": suggestion_id, "projectId": request.projectId, "docId": request.docId,
                   "mode": MODE, "outcome": outcome, "grounded": written.grounded, "suggested": written.text,
                   "kept": kept}
        try:
            answer = await self._sink.learn(payload, request.agentId)
        except Exception as e:  # the port never raises; a broken one still must not touch the run
            logger.warning("Clio request %s: learn failed (%s)", request.requestId, type(e).__name__)
            return
        reason = getattr(answer, "reason", None)
        if reason is not None:
            logger.info("Clio request %s: the %s outcome was dropped (%s)", request.requestId, outcome, reason)

    async def _kept(self, work: ClioWork, block_ids: Sequence[str]) -> str:
        """The plain text of the blocks once they have stayed as they are for the settle window; "" when a block
        is missing in the end."""
        if not block_ids:
            return ""
        view = work.session.view
        started = self._clock()
        last, since = None, started
        while True:
            now = self._clock()
            snapshot = tuple(getattr(view.block(b), "hash", None) for b in block_ids)
            if snapshot != last:
                last, since = snapshot, now
            if None not in snapshot and now - since >= self._settle:
                break
            if now - started >= self._settle_max:
                break
            await asyncio.sleep(POLL_SECONDS)
        blocks = [view.block(b) for b in block_ids]
        if any(b is None for b in blocks):
            return ""
        return "\n".join(b.text for b in blocks).strip()
