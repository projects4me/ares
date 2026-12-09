"""
Writes one proactive suggestion (Clio D-004's writer) from the gate's answer: streams the writer model's HTML into a
proposed block right after the target, checks the finished draft against the workspace (clio_grounding: rewritten
once on violations, labelled ungrounded when it could not be checked), then
- create: ends the stream, so the proposed block is the suggestion;
- revise: takes the streamed block back out and proposes one replaceBlocks of the target with the same content, so
  the person accepts or rejects the revision as one change.

The target must still have the hash the trigger saw: a target that changed or is gone, or a write the doc server
refuses as stale or conflicting, means no suggestion (no retry: Clio does not write against a person who is typing).
A person rejecting the stream, the server removing it, or its lease ending, stops the model and leaves nothing. A
failure or cancellation cancels the stream, so no half suggestion is left. Prompts, doc text and the suggestion are never logged.
"""

import asyncio
import contextlib
import logging
import uuid
from dataclasses import dataclass
from typing import List, Optional, Tuple

from app.adapters.base_ai_adapter import BaseAIAdapter
from app.schemas import collab_errors as errors
from app.schemas.clio_gate import ACTION_CREATE, GateAnswer
from app.schemas.collab_doc_view import DocView, FeedBlock
from app.schemas.collab_intents import LeaseEnded, ReplaceBlocks, StreamStarted, SuggestionDecided
from app.schemas.grounding import Knowledge
from app.services import docs_prompts
from app.services.clio_grounding import ClioGrounding
from app.services.clio_subjects import extract_subjects
from app.services.clio_work import ClioWork
from app.services.model_output import unfence
from app.services.prosemirror_html import html_to_nodes, nodes_to_text

logger = logging.getLogger(__name__)

# The doc moved under the write: the target is being edited, so Clio leaves it.
UNSETTLED = (errors.Stale, errors.Conflict, errors.LeaseConflict)
REJECTED = "rejected"
CANCEL_WAIT_SECONDS = 5.0

# How the stream ended.
_WRITTEN, _REJECTED, _LEASE_ENDED = "written", "rejected", "lease_ended"


@dataclass(frozen=True)
class Written:
    """What the write left in the doc: the suggestion's id, or None for nothing (rejected: the person rejected it
    while it streamed). text is the plain text Clio wrote, block_ids the blocks of the suggestion (what the person
    keeps, for the outcome) and grounded whether the draft was checked against the workspace without a reason
    against it."""

    suggestion_id: Optional[str] = None
    rejected: bool = False
    text: str = ""
    block_ids: Tuple[str, ...] = ()
    grounded: bool = False


class ProactiveWriter:
    def __init__(self, adapter: BaseAIAdapter, grounding: Optional[ClioGrounding] = None):
        self._adapter = adapter
        self._grounding = grounding

    async def write(self, work: ClioWork, answer: GateAnswer, expected_hash: str, title: str) -> Written:
        target = _unchanged(work.session.view, answer.target_block_id, expected_hash)
        if target is None:
            return Written()
        knowledge = await self._knowledge(work, title, target)
        view = work.session.view  # re-read: the doc may have moved while Mnemosyne answered
        target = _unchanged(view, answer.target_block_id, expected_hash)
        if target is None:
            return Written()
        stream_id = uuid.uuid4().hex
        try:
            stream = await work.session.stream_start(stream_id, view.read_set([target.block_id]), target.block_id,
                                                     answer.title)
        except UNSETTLED as e:
            logger.info("Clio request %s: the target moved (%s); no suggestion", work.request.requestId, e.code)
            return Written()
        try:
            ended, html, grounded = await self._stream(work, stream_id, stream, self._message(view, target, answer, title,
                                                                                     knowledge), knowledge)
            if ended != _WRITTEN:
                await _cancel(work, stream_id)
                return Written(rejected=ended == _REJECTED)
            nodes = html_to_nodes(html)
            if not nodes:
                await _cancel(work, stream_id)
                return Written()
            if answer.action == ACTION_CREATE:
                await work.session.stream_end(stream_id, nodes)
                return Written(stream.suggestion_id, text=nodes_to_text(nodes), block_ids=(stream.block_id,),
                               grounded=grounded)
            await _cancel(work, stream_id)
            return await self._replace(work, answer, expected_hash, nodes, grounded)
        except UNSETTLED as e:
            # The person edited under the stream: take it out and leave no suggestion.
            await _cancel(work, stream_id)
            logger.info("Clio request %s: the doc moved under the stream (%s); no suggestion",
                        work.request.requestId, e.code)
            return Written()
        except BaseException:
            await _cancel(work, stream_id)
            raise

    async def _knowledge(self, work: ClioWork, title: str, target: FeedBlock) -> Knowledge:
        if self._grounding is None:
            return Knowledge()
        subjects = extract_subjects(title, "", target.text)
        return await self._grounding.knowledge(subjects, work.request.actedFor, work.request.agentId)

    @staticmethod
    def _message(view: DocView, target: FeedBlock, answer: GateAnswer, title: str, knowledge: Knowledge) -> str:
        before, after = _around(view, target.block_id)
        return docs_prompts.proactive_message(title, answer.action, answer.title, answer.intent, target.text,
                                              before, after, knowledge.block)

    async def _stream(self, work: ClioWork, stream_id: str, stream: StreamStarted, message: str,
                      knowledge: Knowledge) -> Tuple[str, str, bool]:
        """Runs the model beside the session's events: (how it ended, the draft's HTML, whether it is grounded)."""
        html: List[str] = []
        grounded: List[bool] = []
        producing = asyncio.create_task(self._produce(work, stream_id, message, html, knowledge, grounded))
        waiting = asyncio.create_task(work.events.get())
        try:
            while True:
                await asyncio.wait({producing, waiting}, return_when=asyncio.FIRST_COMPLETED)
                if waiting.done():
                    ended = _ending(waiting.result(), stream)
                    if ended:
                        return ended, "", False
                    waiting = asyncio.create_task(work.events.get())
                if producing.done():
                    producing.result()
                    return _WRITTEN, html[0] if html else "", bool(grounded and grounded[0])
        finally:
            for task in (producing, waiting):
                task.cancel()
            await asyncio.gather(producing, waiting, return_exceptions=True)

    async def _produce(self, work: ClioWork, stream_id: str, message: str, html: List[str],
                       knowledge: Knowledge, grounded: List[bool]) -> None:
        text, sent = "", []
        system = docs_prompts.proactive_system(bool(knowledge.block))
        async with contextlib.aclosing(work.meter.stream(
                self._adapter, [{"role": "user", "content": message}], system=system)) as deltas:
            async for delta in deltas:
                text += delta
                nodes = html_to_nodes(unfence(text, final=False), partial=True)
                if nodes and nodes != sent:
                    sent = nodes
                    await work.session.stream_update(stream_id, nodes)
        draft = unfence(text, final=True)
        html[:] = [draft]
        if self._grounding is None or not html_to_nodes(draft):
            return
        checked = await self._grounding.check(draft, knowledge, work.request.actedFor, work.request.agentId,
                                              work.meter)
        grounded[:] = [checked.result.grounded]
        nodes = html_to_nodes(checked.html) if checked.rewritten else []
        if nodes:
            html[:] = [checked.html]
            await work.session.stream_update(stream_id, nodes)

    @staticmethod
    async def _replace(work: ClioWork, answer: GateAnswer, expected_hash: str, nodes: List[dict],
                       grounded: bool) -> Written:
        view = work.session.view
        if _unchanged(view, answer.target_block_id, expected_hash) is None:
            return Written()
        try:
            proposed = await work.session.propose(view.read_set([answer.target_block_id]),
                                                  [ReplaceBlocks([answer.target_block_id], nodes)], answer.title)
        except UNSETTLED as e:
            logger.info("Clio request %s: the target moved (%s); no suggestion", work.request.requestId, e.code)
            return Written()
        if not proposed.suggestion_ids:
            return Written()
        return Written(proposed.suggestion_ids[0], text=nodes_to_text(nodes), block_ids=tuple(proposed.block_ids),
                       grounded=grounded)


def _unchanged(view: DocView, block_id: str, expected_hash: str) -> Optional[FeedBlock]:
    """The block when the view still has it with the hash the trigger saw, else None."""
    block = view.block(block_id)
    return block if block is not None and block.hash == expected_hash else None


def _around(view: DocView, block_id: str) -> Tuple[str, str]:
    """The text of the blocks right before and after the block."""
    blocks = view.blocks
    index = next(i for i, b in enumerate(blocks) if b.block_id == block_id)
    before = blocks[index - 1].text if index > 0 else ""
    after = blocks[index + 1].text if index + 1 < len(blocks) else ""
    return before, after


def _ending(event, stream: StreamStarted) -> Optional[str]:
    if isinstance(event, LeaseEnded) and event.lease_id == stream.lease_id:
        return _LEASE_ENDED
    if isinstance(event, SuggestionDecided) and event.suggestion_id == stream.suggestion_id:
        # Rejected by the person, or removed by the server (expired; a streaming block cannot be accepted): either
        # way the stream is gone.
        return _REJECTED if event.state == REJECTED else _LEASE_ENDED
    return None


async def _cancel(work: ClioWork, stream_id: str) -> None:
    """Takes the stream back out of the doc; best effort and bounded, the stream or the session may be gone (the
    session's end removes the stream anyway)."""
    try:
        await asyncio.wait_for(work.session.stream_cancel(stream_id), CANCEL_WAIT_SECONDS)
    except Exception as e:  # never hides the error or cancellation that brought it here
        if not isinstance(e, errors.CollabError):
            logger.info("Clio request %s: the stream was not cancelled (%s)", work.request.requestId,
                        type(e).__name__)
