"""
Turns Mnemosyne's conflicts into review notes (Clio D-011): when what a doc says disagrees with its sources, the
doc gets a note showing both sides, never a rewrite.

For the subjects of the target blocks (clio_subjects), a conflict is kept when it has a claim side from this doc
(source type `doc`, id = the doc id) whose quote sits in a target block. The note names both sides, each with its
evidence (the claim's quote and source, or the fact and its code location), and says so when the conflict is
possibly stale. No model call. Mnemosyne failing or being down gives no notes. Quotes and doc text are never logged.
"""

import asyncio
import json
from dataclasses import dataclass
from typing import List, Optional, Sequence

from app.schemas.collab_doc_view import FeedBlock
from app.schemas.knowledge import Conflict, ConflictSide, ConflictsResult
from app.services.clio_subjects import extract_subjects

MAX_SUBJECTS = 5


@dataclass(frozen=True)
class ConflictNote:
    block_id: str
    start: int
    end: int
    text: str
    severity: str = "warning"


class ClioConflictNotes:
    def __init__(self, mnemosyne):
        self._mnemosyne = mnemosyne

    async def notes(self, doc_id: str, blocks: Sequence[FeedBlock], acted_for: str, agent_id: str,
                    repository: Optional[str] = None) -> List[ConflictNote]:
        subjects = extract_subjects(selection_html="\n".join(b.text for b in blocks), limit=MAX_SUBJECTS)
        notes: List[ConflictNote] = []
        seen = set()
        answers = await asyncio.gather(*(self._mnemosyne.conflicts(s, acted_for, agent_id, repository)
                                         for s in subjects))
        for answer in answers:
            if not isinstance(answer, ConflictsResult):
                continue
            for conflict in answer.conflicts:
                note = build_note(conflict, doc_id, blocks)
                if note is None:
                    continue
                key = (note.block_id, note.start, note.text)
                if key not in seen:
                    seen.add(key)
                    notes.append(note)
        return notes


def build_note(conflict: Conflict, doc_id: str, blocks: Sequence[FeedBlock]) -> Optional[ConflictNote]:
    own = next((s for s in conflict.sides if _from_doc(s, doc_id) and s.quote.strip()), None)
    if own is None:
        return None
    quote = own.quote.strip()
    for block in blocks:
        start = block.text.find(quote)
        if start != -1:
            other = next((s for s in conflict.sides if s is not own), None)
            return ConflictNote(block.block_id, start, start + len(quote), _text(conflict, own, other))
    return None


def _from_doc(side: ConflictSide, doc_id: str) -> bool:
    return side.role == "claim" and side.source is not None and side.source.type == "doc" \
        and side.source.id == str(doc_id)


def _text(conflict: Conflict, own: ConflictSide, other: Optional[ConflictSide]) -> str:
    lines = [f"This disagrees with its sources about {conflict.subject} ({conflict.predicate})."]
    lines.append(f'The doc says: "{own.quote.strip()}"')
    if other is not None:
        lines.append(_other(other))
    if conflict.possibly_stale:
        lines.append("Possibly stale: a source may have changed since this was checked.")
    return "\n".join(lines)


def _other(side: ConflictSide) -> str:
    if side.role == "claim" and side.source is not None:
        where = f"{side.source.type} {side.source.id}"
        return f'{where} says: "{side.quote.strip()}"'
    where = ", ".join(f"{e.path}:{e.line_start}-{e.line_end} ({e.repository}@{e.commit})" for e in side.evidence)
    fact = json.dumps(side.value, sort_keys=True)
    return f"The code has {side.predicate} {fact}" + (f" at {where}" if where else "")
