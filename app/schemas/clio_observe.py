"""
Domain types of Clio's proactive first pass (Clio D-004, D-008): what the watch observed and what the first
pass hands on.

- ActivityPing: a watch's word that people changed a doc in a proactive AI mode (Hermes D-035); no content.
- ObservedBlock / ObservedSnapshot: the whole doc as an observe session's `snapshot` shows it (Hermes D-036, D-037).
- ObservedChange: one block changed by one person, as the doc server's feed reported it.
- ObservedBatch: the people's changes of one `changes` frame, with the blocks inside pending suggestions.
- ProactiveCandidate: settled changes that passed the rules, worth a gate call, with Mnemosyne's violations.

Authors are user ids; an empty set means unknown (blocks from before authorship, or written only by agents).
"""

from dataclasses import dataclass, field
from typing import FrozenSet, List, Tuple, Union

from app.schemas.knowledge import Violation


@dataclass(frozen=True)
class ActivityPing:
    doc_id: str
    project_id: str
    ai_mode: str  # mine or everywhere
    by: Tuple[str, ...]  # the people whose updates were in the batch
    at: str  # ISO 8601, the server's clock


@dataclass(frozen=True)
class ObservedBlock:
    block_id: str
    text: str
    hash: str
    authors: FrozenSet[str]


@dataclass(frozen=True)
class ObservedChange:
    block_id: str
    text: str
    hash: str
    authors: FrozenSet[str]  # who wrote the block
    by: str  # who made this change
    neighbours: Tuple[str, ...] = ()  # ids of the blocks next to this one


@dataclass(frozen=True)
class ProactiveCandidate:
    doc_id: str
    person: str
    block_ids: Tuple[str, ...]
    violations: List[Violation] = field(default_factory=list)
    changes: Tuple[ObservedChange, ...] = ()


@dataclass(frozen=True)
class ObservedSnapshot:
    """The doc in document order; the observe session's first event and every resync."""

    doc_id: str
    blocks: Tuple[ObservedBlock, ...]
    pending_block_ids: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class ObservedBatch:
    """One `changes` frame: a change per person per block they touched (agents' and restores' changes left out)."""

    doc_id: str
    changes: Tuple[ObservedChange, ...]
    pending_block_ids: FrozenSet[str] = frozenset()


ObserveEvent = Union[ObservedSnapshot, ObservedBatch]
