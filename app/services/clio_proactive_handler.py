"""
The Clio handler of kind `proactive` (Clio D-004, D-009, D-010, D-011): one run inside the write session the
proactive starter queued, on the row Clio created for it.

1. Re-read the target blocks (the request's blockIds) from the session's snapshot: a block that is gone, or whose
   hash is not the one the trigger saw (blockHashes; changed, or being typed in), ends the run with no suggestion.
2. Conflict notes first (clio_conflict_notes): when Mnemosyne reports that a target block disagrees with its
   sources, each disagreement is a note on the block, and nothing is written.
3. With no room left for the person (the ledger's open limit), the run ends with no model call. Otherwise the gate
   (clio_gate) decides on the targets, their neighbours, Mnemosyne's violations of what is written and the doc's
   pending and rejected sections; a decline ends the run with no suggestion (a normal, done row).
4. The writer (clio_proactive_writer) streams the suggestion. It is registered in the ledger, and the session stays
   open until the person decides it or it is due: at expiry the handler returns, the pipeline sends `stop` and the
   collab server records the suggestion as expired. A rejection (while streaming or after) is recorded as a
   rejected section, so the gate does not bring it back.
5. Every outcome (accepted, edited, rejected, expired) goes to Mnemosyne's learn (clio_outcomes); the run is never
   affected by it.

The gate's and the writer's usage go to the run's meter, which the pipeline reports on the row (aa-5317). Notes are
not ledger entries: they are never decided, so they could not free a slot. Doc text, prompts and suggestions are
never logged.

Env (until the per-doc limits come from Gaia):
- CLIO_PROACTIVE_MAX_OPEN: open proactive suggestions per person per doc (default 3)
- CLIO_PROACTIVE_EXPIRY_MINUTES: how long a proactive suggestion stays open (default 30)
"""

import asyncio
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

from app.schemas import collab_errors as errors
from app.schemas.clio_gate import GateAnswer, GateBlock, GateDeclined, GateInput, GateSection
from app.schemas.collab_doc_view import DocView, FeedBlock
from app.schemas.collab_intents import Quote, SuggestionDecided
from app.schemas.knowledge import ValidateResult, Violation
from app.services.clio_conflict_notes import ClioConflictNotes, ConflictNote
from app.services.clio_gate import ClioGate
from app.services.clio_outcomes import ClioOutcomes
from app.services.clio_ports import DocTitleSource
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_writer import ProactiveWriter, Written
from app.services.clio_title import read_title
from app.services.clio_work import ClioWork
from app.services.knowledge_ports import KnowledgeSource

logger = logging.getLogger(__name__)

DEFAULT_MAX_OPEN = 3
DEFAULT_EXPIRY_MINUTES = 30
REJECTED = "rejected"
RESERVATION_PREFIX = "run:"  # the ledger entry holding the person's slot while the gate and the writer work


@dataclass(frozen=True)
class ProactiveLimits:
    max_open: int = DEFAULT_MAX_OPEN
    expiry_minutes: int = DEFAULT_EXPIRY_MINUTES

    @classmethod
    def from_env(cls) -> "ProactiveLimits":
        return cls(_positive_int("CLIO_PROACTIVE_MAX_OPEN", DEFAULT_MAX_OPEN),
                   _positive_int("CLIO_PROACTIVE_EXPIRY_MINUTES", DEFAULT_EXPIRY_MINUTES))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


OUTCOME_TIMEOUT_SECONDS = 10.0  # settling plus the learn call; a slow Mnemosyne must not hold the run


class ClioProactiveHandler:
    def __init__(self, gate: ClioGate, writer: ProactiveWriter, ledger: ProactiveLedger, titles: DocTitleSource,
                 conflicts: Optional[ClioConflictNotes] = None, knowledge: Optional[KnowledgeSource] = None,
                 limits: Optional[ProactiveLimits] = None, clock: Callable[[], datetime] = _utc_now,
                 outcomes: Optional[ClioOutcomes] = None):
        """clock must be the ledger's, so the wait for a decision ends at the ledger's deadline."""
        self._gate = gate
        self._writer = writer
        self._ledger = ledger
        self._titles = titles
        self._conflicts = conflicts
        self._knowledge = knowledge
        self._limits = limits or ProactiveLimits.from_env()
        self._clock = clock
        self._outcomes = outcomes

    async def handle(self, work: ClioWork) -> None:
        request = work.request
        if not request.blockHashes:
            logger.warning("Clio request %s: a proactive run without block hashes acts nowhere", request.requestId)
            return
        if not request.blockIds:
            logger.warning("Clio request %s: a proactive run without target blocks acts nowhere", request.requestId)
            return
        targets = _settled_targets(work.session.view, request.blockIds, request.blockHashes)
        if targets is None:
            logger.info("Clio request %s: a target block moved since the trigger; no suggestion", request.requestId)
            return
        if await self._noted(work, targets):
            return
        doc_id, person = request.docId, request.actedFor
        # Hold the person's slot from the room check on, so two runs for them cannot both write into one slot.
        reservation = RESERVATION_PREFIX + request.requestId
        if self._ledger.try_add(doc_id, person, reservation, self._limits.expiry_minutes,
                                self._limits.max_open) is None:
            logger.info("Clio request %s: the person has no room for another suggestion", request.requestId)
            return
        try:
            written, answer = await self._suggest(work, targets)
        finally:
            self._ledger.decide(doc_id, reservation)
        if written is None or written.suggestion_id is None:
            return
        deadline = self._ledger.add(doc_id, person, written.suggestion_id, self._limits.expiry_minutes,
                                    answer.title, answer.target_block_id)
        try:
            state = await self._decision(work, written.suggestion_id, deadline)
        finally:
            self._ledger.decide(doc_id, written.suggestion_id)
        if state == REJECTED:
            self._ledger.reject_title(doc_id, answer.title, answer.target_block_id)
        if self._outcomes is not None:
            try:
                await asyncio.wait_for(self._outcomes.report(work, written.suggestion_id, written, state),
                                       OUTCOME_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                logger.warning("Clio request %s: reporting the outcome timed out", request.requestId)
        logger.info("Clio request %s: the proactive suggestion was %s", request.requestId, state or "expired")

    async def _suggest(self, work: ClioWork, targets: Sequence[FeedBlock]) -> Tuple[Optional[Written],
                                                                                   Optional[GateAnswer]]:
        """The gate, then the writer when it acts: (what was written, the gate's answer); (None, None) on a
        decline. A section rejected while it streamed is recorded at once."""
        outcome = await self._gate.decide(await self._gate_input(work, targets), work.meter)
        if isinstance(outcome, GateDeclined):
            return None, None
        answer = outcome.answer
        title = await read_title(self._titles, work)
        written = await self._writer.write(work, answer, work.request.blockHashes[answer.target_block_id], title)
        if written.rejected:
            self._ledger.reject_title(work.request.docId, answer.title, answer.target_block_id)
        return written, answer

    async def _noted(self, work: ClioWork, targets: Sequence[FeedBlock]) -> bool:
        """Leaves the conflict notes on the targets; True when Mnemosyne reported any."""
        if self._conflicts is None:
            return False
        request = work.request
        notes = await self._conflicts.notes(request.docId, targets, request.actedFor, request.agentId)
        hashes = {block.block_id: block.hash for block in targets}
        for note in notes:
            if note.block_id in hashes:
                await self._note(work, note, hashes[note.block_id])
        return bool(notes)

    @staticmethod
    async def _note(work: ClioWork, note: ConflictNote, read_hash: str) -> None:
        """Writes the note on the block as it was read; a block that moved, or a refusal, skips it."""
        view = work.session.view
        block = view.block(note.block_id)
        if block is None or block.hash != read_hash:
            return
        try:
            await work.session.note(view.read_set([note.block_id]), note.block_id, note.text,
                                    Quote(note.start, note.end), note.severity)
        except errors.SessionClosed:
            raise
        except errors.CollabError as e:
            logger.info("Clio request %s: a conflict note was refused (%s)", work.request.requestId, e.code)

    async def _gate_input(self, work: ClioWork, targets: Sequence[FeedBlock]) -> GateInput:
        doc_id = work.request.docId
        return GateInput(
            changed=tuple(GateBlock(b.block_id, b.text) for b in targets),
            allowed_block_ids=tuple(b.block_id for b in targets),
            neighbours=tuple(GateBlock(b.block_id, b.text) for b in _neighbours(work.session.view, targets)),
            violations=tuple(await self._violations(work, targets)),
            pending=tuple(GateSection(t, b) for t, b in self._ledger.open_sections(doc_id)),
            rejected=tuple(GateSection(t, b) for t, b in self._ledger.rejected_sections(doc_id)),
        )

    async def _violations(self, work: ClioWork, targets: Sequence[FeedBlock]) -> List[Violation]:
        """Mnemosyne's violations of what the targets say; none when it cannot be had."""
        if self._knowledge is None:
            return []
        request = work.request
        try:
            answer = await self._knowledge.validate("\n".join(b.text for b in targets), request.actedFor,
                                                    request.agentId)
        except Exception as e:  # the port never raises; a broken one still must not stop the run
            logger.warning("Clio request %s: validate failed (%s)", request.requestId, type(e).__name__)
            return []
        return list(answer.violations) if isinstance(answer, ValidateResult) else []

    async def _decision(self, work: ClioWork, suggestion_id: str, deadline: datetime) -> Optional[str]:
        """The person's decision on the suggestion (accepted, edited, rejected, or expired by the server), or None
        once the deadline passed. Events already queued are read first, even past the deadline."""
        while True:
            left = (deadline - self._clock()).total_seconds()
            if not work.events.empty():
                event = work.events.get_nowait()
            elif left <= 0:
                return None
            else:
                try:
                    event = await asyncio.wait_for(work.events.get(), left)
                except asyncio.TimeoutError:
                    return None
            if isinstance(event, SuggestionDecided) and event.suggestion_id == suggestion_id:
                return event.state


def _settled_targets(view: DocView, block_ids: Sequence[str],
                     hashes: Mapping[str, str]) -> Optional[List[FeedBlock]]:
    """The target blocks in doc order, or None when one is gone or does not have the hash the trigger saw."""
    targets = []
    for block_id in block_ids:
        block = view.block(block_id)
        if block is None or block.hash != hashes.get(block_id):
            return None
        targets.append(block)
    order = {block.block_id: index for index, block in enumerate(view.blocks)}
    return sorted(targets, key=lambda b: order[b.block_id])


def _neighbours(view: DocView, targets: Sequence[FeedBlock]) -> List[FeedBlock]:
    """The blocks right before and after each target that are not targets, in doc order."""
    blocks = view.blocks
    ids = {b.block_id for b in targets}
    near: List[Tuple[int, FeedBlock]] = []
    for index, block in enumerate(blocks):
        if block.block_id in ids:
            continue
        before = index > 0 and blocks[index - 1].block_id in ids
        after = index + 1 < len(blocks) and blocks[index + 1].block_id in ids
        if before or after:
            near.append((index, block))
    return [block for _, block in near]


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name) or default)
    except ValueError:
        return default
    return value if value > 0 else default
