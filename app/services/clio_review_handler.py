"""
The Clio handler of kind `review`: reads the whole doc, asks the model for findings and leaves each one as a
note on the block it is about, with a proposed replacement of the quoted text where the finding has a concrete fix.

The doc text is the block texts in order, one per line (headings on their own lines). A finding's quote must
sit inside one block; a quote that spans blocks or is not found is dropped. Each finding is written on its own:
a note (warning for inconsistency and missing, info otherwise) and, with a replacement, a replaceText
suggestion on the same range with the message as its reason. A write the doc moved under is retried once with
the quote found again in the fresh text (dropped when it is gone); a conflict on the replacement keeps the note;
a finding the server refuses is dropped on its own. Stays within the session's maxOpenNotes and
maxOpenSuggestions. Done when a note was written or there was nothing to report; failed doc_busy when every
finding was refused. Findings, quotes and doc text are never logged.
"""

import html
import logging
from contextlib import aclosing
from dataclasses import dataclass
from typing import List, Optional

from app.adapters.base_ai_adapter import BaseAIAdapter
from app.schemas import collab_errors as errors
from app.schemas.collab_doc_view import DocView
from app.schemas.collab_intents import Quote, ReplaceText
from app.schemas.grounding import Knowledge
from app.schemas.docs import FindingCategory, ReviewFinding
from app.services import docs_prompts
from app.services.ai_call import AIProviderError
from app.services.clio_grounding import ClioGrounding
from app.services.clio_subjects import extract_subjects
from app.services.prosemirror_html import html_to_nodes, nodes_to_text
from app.services.clio_endings import DOC_BUSY, MODEL_ERROR
from app.services.clio_ports import ClioPipelineError, DocTitleSource
from app.services.clio_title import read_title
from app.services.clio_work import ClioWork
from app.services.docs_review_service import keep_valid_findings, parse_findings
from app.services.docs_settings import review_settings

logger = logging.getLogger(__name__)

WARNING_CATEGORIES = (FindingCategory.inconsistency, FindingCategory.missing)


@dataclass(frozen=True)
class _Located:
    finding: ReviewFinding
    block_id: str
    start: int
    end: int


class ClioReviewHandler:
    def __init__(self, adapter: BaseAIAdapter, titles: DocTitleSource, grounding: Optional[ClioGrounding] = None):
        self._adapter = adapter
        self._titles = titles
        self._grounding = grounding

    async def handle(self, work: ClioWork) -> None:
        title = await read_title(self._titles, work)
        text = _doc_text(work.session.view)
        if not text.strip():
            return
        knowledge = await self._knowledge(work, title, text)
        findings = keep_valid_findings(await self._findings(work, title, text, knowledge), text)
        located = [item for item in (_locate(work.session.view, f) for f in findings) if item]
        view = work.session.view
        limits = work.session.ready.limits
        notes_left = limits.max_open_notes - len(view.notes)
        suggestions_left = limits.max_open_suggestions - sum(
            1 for s in view.suggestions if s.get("state", "pending") == "pending")
        written = refused = 0
        for item in located:
            if notes_left <= 0:
                break
            try:
                noted = await work.write(lambda v, i=item: self._note(work, v, i))
            except ClioPipelineError:
                refused += 1
                continue
            except errors.SessionClosed:
                raise
            except errors.CollabError as e:
                logger.info("Clio request %s: a note was refused (%s)", work.request.requestId, e.code)
                refused += 1
                continue
            if not noted:
                continue
            written += 1
            notes_left -= 1
            if item.finding.replacement and suggestions_left > 0:
                # The replacement's check records this finding's one grounding result.
                if await self._replace(work, item, knowledge):
                    suggestions_left -= 1
            elif self._grounding:
                self._grounding.record_note(knowledge)
        if refused and not written:
            raise ClioPipelineError(DOC_BUSY)

    async def _knowledge(self, work: ClioWork, title: str, text: str) -> Knowledge:
        if self._grounding is None:
            return Knowledge()
        headings = [b.text for b in work.session.view.blocks if b.type == "heading"]
        subjects = extract_subjects(title, "", text, headings)
        return await self._grounding.knowledge(subjects, work.request.actedFor, work.request.agentId)

    async def _findings(self, work: ClioWork, title: str, text: str, knowledge: Knowledge) -> List:
        message = docs_prompts.review_message(title, text, knowledge.block)
        reply = ""
        stream = work.meter.stream(self._adapter, [{"role": "user", "content": message}],
                                   system=docs_prompts.review_system(bool(knowledge.block)),
                                   max_tokens=review_settings().max_tokens)
        async with aclosing(stream):
            async for delta in stream:
                reply += delta
        try:
            return parse_findings(reply)
        except AIProviderError:
            raise ClioPipelineError(MODEL_ERROR) from None

    async def _note(self, work: ClioWork, view: DocView, item: _Located) -> bool:
        """Writes the note; False when the quote is gone from the fresh view."""
        found = _find(view, item)
        if found is None:
            return False
        start, end = found
        await work.session.note(view.read_set([item.block_id]), item.block_id, item.finding.message,
                                Quote(start, end), _severity(item.finding))
        return True

    async def _checked(self, work: ClioWork, item: _Located, knowledge: Knowledge) -> str:
        """The replacement after validation: rewritten once on violations, kept (ungrounded) when a violation
        is left or Mnemosyne could not be had."""
        replacement = item.finding.replacement
        if self._grounding is None:
            return replacement
        draft = f"<p>{html.escape(replacement, quote=False)}</p>"
        checked = await self._grounding.check(draft, knowledge, work.request.actedFor, work.request.agentId,
                                              work.meter)
        if not checked.rewritten:
            return replacement
        return nodes_to_text(html_to_nodes(checked.html)).strip() or replacement

    async def _replace(self, work: ClioWork, item: _Located, knowledge: Knowledge) -> bool:
        """Proposes the replacement; any refusal but the session closing leaves the note alone."""
        replacement = await self._checked(work, item, knowledge)

        async def send(view: DocView) -> bool:
            found = _find(view, item)
            if found is None:
                return False
            try:
                await work.session.propose(view.read_set([item.block_id]),
                                           [ReplaceText(item.block_id, found[0], found[1], replacement)],
                                           item.finding.message)
            except errors.Conflict:
                return False
            return True

        try:
            return await work.write(send)
        except errors.SessionClosed:
            raise
        except (ClioPipelineError, errors.CollabError) as e:
            logger.info("Clio request %s: a replacement was refused (%s)", work.request.requestId,
                        getattr(e, "code", "doc_busy"))
            return False


def _doc_text(view: DocView) -> str:
    return "\n".join(block.text for block in view.blocks)


def _locate(view: DocView, finding: ReviewFinding) -> Optional[_Located]:
    """The first block holding the quote, with its range there; None when no single block does."""
    for block in view.blocks:
        start = block.text.find(finding.quote)
        if start != -1:
            return _Located(finding, block.block_id, start, start + len(finding.quote))
    return None


def _find(view: DocView, item: _Located) -> Optional[tuple]:
    """The quote's range in the block as the view has it now, None when the block or the quote is gone."""
    block = view.block(item.block_id)
    if block is None:
        return None
    quote = item.finding.quote
    if block.text[item.start:item.end] == quote:
        return item.start, item.end
    start = block.text.find(quote)
    return (start, start + len(quote)) if start != -1 else None


def _severity(finding: ReviewFinding) -> str:
    return "warning" if finding.category in WARNING_CATEGORIES else "info"
