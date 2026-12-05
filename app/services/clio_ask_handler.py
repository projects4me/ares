"""
The Clio handler of kind `ask`: streams the model's answer into the doc as a proposed block the person accepts
or rejects, and, for a selection, proposes deleting the selected blocks once the answer is complete.

One attempt: stream.start after the last selected block (or the doc's last block), each model delta ->
accumulated HTML -> nodes -> stream.update, then stream.end. A stream whose lease ended (the person edited or
deleted the blocks under it) stops the model and the whole answer is tried once more from the fresh view; the
second time it gives up with doc_busy. With grounding (Clio D-005), the facts for the request's subjects go into
the prompt as rules before the model writes, and once it has finished the stream stays open while the answer is
validated: a rewrite replaces the whole block with one more stream.update. Grounding never fails or delays the
answer beyond the Mnemosyne timeout; an answer it could not check is ungrounded. A person rejecting the block stops the model and ends the run; a failure
or cancellation cancels the stream so no half answer is left. Prompts, answers and doc text are never logged.
"""

import asyncio
import contextlib
import logging
import re
import uuid
from typing import List, Optional

from app.adapters.base_ai_adapter import BaseAIAdapter
from app.schemas import collab_errors as errors
from app.schemas.grounding import Knowledge
from app.schemas.collab_intents import DeleteBlocks, LeaseEnded, StreamStarted, SuggestionDecided
from app.services import docs_prompts
from app.services.clio_ask_context import AskContext, ContextLimits, SelectionGone, build_context, consecutive_siblings
from app.services.clio_endings import DOC_BUSY
from app.services.clio_grounding import ClioGrounding
from app.services.clio_subjects import extract_subjects
from app.services.clio_ports import ClioPipelineError, DocTitleSource
from app.services.clio_title import read_title
from app.services.clio_work import ClioWork
from app.services.prosemirror_html import html_to_nodes

logger = logging.getLogger(__name__)

SELECTION_GONE = "selection_gone"
REPLACED_REASON = "Replaced by the answer above"
REJECTED = "rejected"

_FENCE_OPEN = re.compile(r"^\s*```[a-zA-Z]*[ \t]*\n?")
_FENCE_CLOSE = re.compile(r"\n?```\s*$")

# How one attempt ended.
_ANSWERED, _REJECTED, _LEASE_ENDED = "answered", "rejected", "lease_ended"


class ClioAskHandler:
    def __init__(self, adapter: BaseAIAdapter, titles: DocTitleSource, limits: Optional[ContextLimits] = None,
                 grounding: Optional[ClioGrounding] = None):
        self._adapter = adapter
        self._titles = titles
        self._limits = limits or ContextLimits.from_env()
        self._grounding = grounding

    async def handle(self, work: ClioWork) -> None:
        title = await read_title(self._titles, work)
        known: List[Knowledge] = []  # fetched once, whichever attempt first has the selection
        for _ in range(2):
            if await self._attempt(work, title, known) != _LEASE_ENDED:
                return
            logger.info("Clio request %s: the stream's lease ended", work.request.requestId)
        raise ClioPipelineError(DOC_BUSY)

    async def _attempt(self, work: ClioWork, title: str, known: List[Knowledge]) -> str:
        stream_id = uuid.uuid4().hex
        started: List[tuple] = []

        async def start(view):
            try:
                context = build_context(view, work.request.blockIds, self._limits)
            except SelectionGone:
                raise ClioPipelineError(SELECTION_GONE) from None
            if not known:
                known.append(await self._knowledge(work, title, context))
            result = await work.session.stream_start(stream_id, view.read_set(context.read_ids),
                                                     context.after_block_id)
            started[:] = [(context, result)]

        await work.write(start)
        context, stream = started[0]
        try:
            outcome, html = await self._stream_answer(work, stream_id, stream, context, title, known[0])
            if outcome == _REJECTED:
                await self._cancel(work, stream_id)
                return outcome
            if outcome == _LEASE_ENDED:
                return outcome
            nodes = html_to_nodes(_unfence(html, final=True))
            if not nodes:
                await work.session.stream_cancel(stream_id)
                return _ANSWERED
            await work.session.stream_end(stream_id, nodes)
        except BaseException:
            await self._cancel(work, stream_id)
            raise
        if context.selection_ids:
            await work.write(lambda view: self._delete_selection(work, view, context))
        return _ANSWERED

    async def _stream_answer(self, work: ClioWork, stream_id: str, stream: StreamStarted, context: AskContext,
                             title: str, knowledge: Knowledge):
        """Runs the model beside the session's events: (how it ended, the answer's HTML)."""
        message = docs_prompts.ask_message(work.request.prompt, context.selection_html, title,
                                           context.heading_path, context.before, context.after, knowledge.block)
        html: List[str] = []
        producing = asyncio.create_task(self._produce(work, stream_id, message, html, knowledge))
        waiting = asyncio.create_task(work.events.get())
        try:
            while True:
                await asyncio.wait({producing, waiting}, return_when=asyncio.FIRST_COMPLETED)
                if waiting.done():
                    event = waiting.result()
                    waiting = asyncio.create_task(work.events.get())
                    ended = _ending(event, stream)
                    if ended:
                        return ended, ""
                if producing.done():
                    producing.result()
                    return _ANSWERED, html[0] if html else ""
        finally:
            for task in (producing, waiting):
                task.cancel()
            await asyncio.gather(producing, waiting, return_exceptions=True)

    async def _knowledge(self, work: ClioWork, title: str, context: AskContext) -> Knowledge:
        if self._grounding is None:
            return Knowledge()
        subjects = extract_subjects(title, work.request.prompt, context.selection_html, context.heading_path)
        return await self._grounding.knowledge(subjects, work.request.actedFor, work.request.agentId)

    async def _produce(self, work: ClioWork, stream_id: str, message: str, html: List[str],
                       knowledge: Knowledge) -> None:
        text, sent = "", []
        system = docs_prompts.ask_system(bool(knowledge.block))
        async with contextlib.aclosing(work.meter.stream(
                self._adapter, [{"role": "user", "content": message}], system=system)) as deltas:
            async for delta in deltas:
                text += delta
                html[:] = [text]
                nodes = html_to_nodes(_unfence(text, final=False), partial=True)
                if nodes and nodes != sent:
                    sent = nodes
                    await work.session.stream_update(stream_id, nodes)
        await self._ground(work, stream_id, text, html, knowledge)

    async def _ground(self, work: ClioWork, stream_id: str, text: str, html: List[str],
                      knowledge: Knowledge) -> None:
        """Validates the finished answer with the stream still open; a rewrite replaces the block's content."""
        if self._grounding is None:
            return
        answer = _unfence(text, final=True)
        if not html_to_nodes(answer):
            return
        checked = await self._grounding.check(answer, knowledge, work.request.actedFor, work.request.agentId,
                                              work.meter)
        nodes = html_to_nodes(checked.html) if checked.rewritten else []
        if nodes:
            html[:] = [checked.html]
            await work.session.stream_update(stream_id, nodes)

    async def _delete_selection(self, work: ClioWork, view, context: AskContext):
        ids = context.selection_ids
        if not consecutive_siblings(view, ids):
            logger.info("Clio request %s: the selection is not consecutive siblings; not deleting it",
                        work.request.requestId)
            return None
        return await work.session.propose(view.read_set(ids), [DeleteBlocks(ids)], REPLACED_REASON)

    @staticmethod
    async def _cancel(work: ClioWork, stream_id: str) -> None:
        """Takes the stream back out of the doc; best effort, the session may be gone."""
        with contextlib.suppress(errors.CollabError):
            await work.session.stream_cancel(stream_id)


def _ending(event, stream: StreamStarted) -> Optional[str]:
    if isinstance(event, LeaseEnded) and event.lease_id == stream.lease_id:
        return _LEASE_ENDED
    if isinstance(event, SuggestionDecided) and event.suggestion_id == stream.suggestion_id \
            and event.state == REJECTED:
        return _REJECTED
    return None


def _unfence(text: str, final: bool) -> str:
    """The reply without a Markdown code fence around it; the opening one while it is still being written."""
    text = _FENCE_OPEN.sub("", text, count=1)
    return _FENCE_CLOSE.sub("", text, count=1) if final else text
