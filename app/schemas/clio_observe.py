"""
Domain types of Clio's proactive first pass (Clio D-004, D-008): what the watch observed and what the first
pass hands on.

- ObservedChange: one block changed by one person, as the doc server's feed reported it.
- ProactiveCandidate: settled changes that passed the rules, worth a gate call, with Mnemosyne's violations.
"""

from dataclasses import dataclass, field
from typing import FrozenSet, List, Tuple

from app.schemas.knowledge import Violation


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
