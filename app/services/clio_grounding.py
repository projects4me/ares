"""
Clio's grounding, the part Ask and Review share (Clio D-005): the workspace knowledge a writer works from, and
the check of one draft against the workspace's conventions with at most one rewrite.

Grounding never blocks or stops a run: Mnemosyne being unreachable, refusing or answering nonsense, and the
rewrite's model call failing, all end as an ungrounded result. Knowledge, drafts and doc text are never logged.

Env:
- CLIO_GROUNDING_MAX_SUBJECTS: facts calls per request, run concurrently (default 3)
- CLIO_GROUNDING_MAX_KNOWLEDGE_CHARS: size of the <knowledge> block in the writer's prompt (default 4000)
"""

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from app.adapters.base_ai_adapter import BaseAIAdapter
from app.schemas.grounding import (NOTHING_VISIBLE, STALE, UNAVAILABLE, VIOLATION_LEFT, CheckedDraft, Knowledge,
                                   grounding_result)
from app.schemas.knowledge import (Convention, Evidence, Fact, FactsAnswer, FactsResult, Unavailable,
                                   ValidateAnswer, ValidateResult)
from app.services import docs_prompts
from app.services.clio_ports import SuggestionEvidenceSink
from app.services.clio_settings import VALIDATOR
from app.services.clio_usage import ClioModelError, UsageMeter
from app.services.html_sanitizer import sanitize_html
from app.services.knowledge_ports import KnowledgeSource
from app.services.model_output import strip_code_fence

logger = logging.getLogger(__name__)

DEFAULT_MAX_SUBJECTS = 3
DEFAULT_MAX_KNOWLEDGE_CHARS = 4000


@dataclass(frozen=True)
class GroundingLimits:
    max_subjects: int = DEFAULT_MAX_SUBJECTS
    max_knowledge_chars: int = DEFAULT_MAX_KNOWLEDGE_CHARS

    @classmethod
    def from_env(cls) -> "GroundingLimits":
        return cls(_positive_int("CLIO_GROUNDING_MAX_SUBJECTS", DEFAULT_MAX_SUBJECTS),
                   _positive_int("CLIO_GROUNDING_MAX_KNOWLEDGE_CHARS", DEFAULT_MAX_KNOWLEDGE_CHARS))


class ClioGrounding:
    def __init__(self, source: KnowledgeSource, adapter: BaseAIAdapter, sink: SuggestionEvidenceSink,
                 limits: Optional[GroundingLimits] = None):
        self._source = source
        self._adapter = adapter
        self._sink = sink
        self._limits = limits or GroundingLimits()

    async def knowledge(self, subjects: Sequence[str], acted_for: str, agent_id: str) -> Knowledge:
        """The facts and conventions about the first subjects (clio_subjects.extract_subjects), for the person
        the agent acts for, as a capped <knowledge> block with the evidence of what is in it."""
        subjects = list(dict.fromkeys(subjects))[:self._limits.max_subjects]
        if not subjects:
            return Knowledge(reasons=(NOTHING_VISIBLE,))
        answers = await asyncio.gather(*(self._facts(s, acted_for, agent_id) for s in subjects))
        results = [a for a in answers if isinstance(a, FactsResult)]
        facts = _unique(f for r in results for f in r.facts)
        conventions = _unique(c for r in results for c in r.conventions)
        reasons = []
        if len(results) < len(answers):
            reasons.append(UNAVAILABLE)
        if results and not facts and not conventions:
            reasons.append(NOTHING_VISIBLE)
        if any(r.stale for r in results):
            reasons.append(STALE)
        lines, sources = self._fit(facts, conventions)
        return Knowledge(block=docs_prompts.knowledge_block(lines), sources=tuple(dict.fromkeys(sources)),
                         reasons=tuple(reasons))

    def record_note(self, knowledge: Knowledge) -> None:
        """The grounding result of a note: what the review's knowledge was (a note has no draft to validate)."""
        self._sink.record(grounding_result(list(knowledge.reasons), list(knowledge.sources)))

    async def check(self, draft_html: str, knowledge: Knowledge, acted_for: str, agent_id: str,
                    meter: UsageMeter, subject: Optional[str] = None) -> CheckedDraft:
        """Validates the draft; with violations, asks the model once to rewrite it (its usage goes to the run's
        meter) and validates the rewrite once. The result goes to the evidence sink and comes back with the
        draft to use."""
        html, reasons, rewritten = await self._validated(draft_html, acted_for, agent_id, meter, subject)
        result = grounding_result([*knowledge.reasons, *reasons], list(knowledge.sources))
        self._sink.record(result)
        return CheckedDraft(html=html, result=result, rewritten=rewritten)

    async def _validated(self, draft: str, acted_for: str, agent_id: str, meter: UsageMeter,
                         subject: Optional[str]) -> Tuple[str, List[str], bool]:
        first = await self._validate(draft, acted_for, agent_id, subject)
        reasons = _validation_reasons(first)
        if not isinstance(first, ValidateResult) or not first.violations:
            return draft, reasons, False
        rewrite = await self._rewrite(draft, first, meter)
        if not rewrite:
            return draft, [*reasons, VIOLATION_LEFT], False
        second = await self._validate(rewrite, acted_for, agent_id, subject)
        if isinstance(second, ValidateResult) and len(second.violations) > len(first.violations):
            return draft, [*reasons, VIOLATION_LEFT], False
        return rewrite, _validation_reasons(second), True

    async def _rewrite(self, draft: str, validation: ValidateResult, meter: UsageMeter) -> str:
        message = docs_prompts.rewrite_message(draft, validation.violations)
        text = ""
        try:
            async for delta in meter.stream(self._adapter, [{"role": "user", "content": message}], role=VALIDATOR,
                                            system=docs_prompts.REWRITE_SYSTEM):
                text += delta
        except ClioModelError as e:
            logger.warning("Clio grounding: the rewrite's model call failed (%s)", e.error_type)
            return ""
        return sanitize_html(strip_code_fence(text).strip()).strip()

    async def _facts(self, subject: str, acted_for: str, agent_id: str) -> FactsAnswer:
        try:
            return await self._source.facts(subject, acted_for, agent_id)
        except Exception as e:  # the port never raises; a broken one still must not stop the run
            logger.warning("Clio grounding: facts call failed (%s)", type(e).__name__)
            return Unavailable("error")

    async def _validate(self, draft: str, acted_for: str, agent_id: str, subject: Optional[str]) -> ValidateAnswer:
        try:
            return await self._source.validate(draft, acted_for, agent_id, subject=subject)
        except Exception as e:
            logger.warning("Clio grounding: validate call failed (%s)", type(e).__name__)
            return Unavailable("error")

    def _fit(self, facts: List[Fact], conventions: List[Convention]) -> Tuple[List[str], List[Evidence]]:
        """The rule lines that fit the cap, facts first, and the evidence of the items they render."""
        lines, sources, size = [], [], 0
        items = [(docs_prompts.fact_line(f), f.evidence) for f in facts]
        items += [(docs_prompts.convention_line(c), c.evidence) for c in conventions]
        for line, evidence in items:
            if size + len(line) + 1 > self._limits.max_knowledge_chars:
                break
            lines.append(line)
            sources.extend(evidence)
            size += len(line) + 1
        return lines, sources


def _validation_reasons(answer: ValidateAnswer) -> List[str]:
    if not isinstance(answer, ValidateResult):
        return [UNAVAILABLE]
    reasons = []
    if answer.valid is None:
        reasons.append(NOTHING_VISIBLE)
    if answer.stale:
        reasons.append(STALE)
    if answer.violations:
        reasons.append(VIOLATION_LEFT)
    return reasons


def _unique(items) -> list:
    """Each fact or convention once; a convention is per repository, so the same one in two stays two."""
    seen, unique = set(), []
    for item in items:
        key = (item.subject, getattr(item, "repository", None), item.predicate,
               json.dumps(item.value, sort_keys=True, default=str))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name) or default)
    except ValueError:
        return default
    return value if value > 0 else default
