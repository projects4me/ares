"""
Where Clio may act on its own (Clio D-002, Gaia Docs D-013), decided in code before any row or model call:

- only in the doc's `mine` and `everywhere` modes, never in `off` or `asked`;
- never for a person who opted out of proactive AI on the doc;
- `mine`: only in blocks the triggering person alone wrote;
- `everywhere`: in any block no opted-out person wrote;
- never for a blank triggering person, nor in a block with an unknown or blank author, or whose id is not a block id (fails closed).

A run with no block left does not start; one acts in at most BLOCK_IDS_MAX blocks (the first, in the
trigger's order).
"""

import re
from itertools import islice
from typing import AbstractSet, Iterable

from app.schemas.clio import BLOCK_ID_PATTERN, BLOCK_IDS_MAX
from app.schemas.clio_proactive import (
    AI_MODE_MINE, NOT_STARTED_AI_MODE, NOT_STARTED_NO_BLOCKS, NOT_STARTED_OPTED_OUT, PROACTIVE_MODES,
    ProactiveDecision, ProactiveTrigger)

_BLOCK_ID = re.compile(BLOCK_ID_PATTERN)


class ProactivePolicy:
    """Decides whether a proactive run may start and in which blocks."""

    def decide(self, trigger: ProactiveTrigger, ai_mode: str, opted_out: AbstractSet[str]) -> ProactiveDecision:
        if ai_mode not in PROACTIVE_MODES:
            return ProactiveDecision(False, reason=NOT_STARTED_AI_MODE)
        if not trigger.triggered_by.strip() or trigger.triggered_by in opted_out:
            return ProactiveDecision(False, reason=NOT_STARTED_OPTED_OUT)
        blocks = tuple(islice(self._allowed(trigger, ai_mode, opted_out), BLOCK_IDS_MAX))
        if not blocks:
            return ProactiveDecision(False, reason=NOT_STARTED_NO_BLOCKS)
        return ProactiveDecision(True, blocks)

    @staticmethod
    def _allowed(trigger: ProactiveTrigger, ai_mode: str, opted_out: AbstractSet[str]) -> Iterable[str]:
        for block_id, authors in trigger.blocks.items():
            if not _is_usable_block(block_id, authors):
                continue
            if not opted_out.isdisjoint(authors):
                continue
            if ai_mode == AI_MODE_MINE and set(authors) != {trigger.triggered_by}:
                continue
            yield block_id


def _is_usable_block(block_id: object, authors: AbstractSet[str]) -> bool:
    """A real block id with known, non-blank authors."""
    return (isinstance(block_id, str) and bool(_BLOCK_ID.fullmatch(block_id)) and bool(authors)
            and all(author.strip() for author in authors))
