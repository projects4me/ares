"""
The first pass on settled changes (Clio D-004, D-008): deterministic checks, then Mnemosyne's validate. No model.

A change passes when it has enough new text (CLIO_PROACTIVE_MIN_CHARS), a sentence or block ended, its block is
not inside a pending suggestion, and neither it nor its neighbours are being typed in. The passing text is
validated through the KnowledgeSource; violations go into the candidate. Mnemosyne unavailable means no
violations, never a block.

Env: CLIO_PROACTIVE_MIN_CHARS (default 40)
"""

import asyncio
import os
from dataclasses import dataclass
from typing import AbstractSet, List, Optional, Sequence

from app.schemas.clio_observe import ObservedChange, ProactiveCandidate
from app.schemas.knowledge import ValidateResult, Violation
from app.services.knowledge_ports import KnowledgeSource

DEFAULT_MIN_CHARS = 40
SENTENCE_ENDS = (".", "!", "?", "…", ":", ";")


@dataclass(frozen=True)
class RuleLimits:
    min_chars: int = DEFAULT_MIN_CHARS

    @classmethod
    def from_env(cls) -> "RuleLimits":
        try:
            value = int(os.getenv("CLIO_PROACTIVE_MIN_CHARS") or DEFAULT_MIN_CHARS)
        except ValueError:
            return cls()
        return cls(value if value > 0 else DEFAULT_MIN_CHARS)


class ProactiveRules:
    def __init__(self, knowledge: KnowledgeSource, limits: Optional[RuleLimits] = None):
        self._knowledge = knowledge
        self._limits = limits or RuleLimits()

    async def check(self, doc_id: str, person: str, agent_id: str, changes: Sequence[ObservedChange],
                    typing: AbstractSet[str], pending: AbstractSet[str]) -> Optional[ProactiveCandidate]:
        """A candidate when any settled change passes; None when all are dropped."""
        passing = [change for change in changes if self._passes(change, typing, pending)]
        if not passing:
            return None
        answers = await asyncio.gather(*(self._knowledge.validate(change.text, person, agent_id) for change in passing))
        violations: List[Violation] = []
        for answer in answers:
            if isinstance(answer, ValidateResult):
                violations.extend(answer.violations)
        return ProactiveCandidate(doc_id, person, tuple(change.block_id for change in passing),
                                  violations, tuple(passing))

    def _passes(self, change: ObservedChange, typing: AbstractSet[str], pending: AbstractSet[str]) -> bool:
        text = change.text.strip()
        if len(text) < self._limits.min_chars or not text.endswith(SENTENCE_ENDS):
            return False
        if change.block_id in pending:
            return False
        return change.block_id not in typing and typing.isdisjoint(change.neighbours)
