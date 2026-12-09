"""
The typed answers of the workspace knowledge source (Mnemosyne contract v1: facts and validate).

FactsResult / ValidateResult mirror the contract's answers; Unavailable is the one result for
every failure (no URL, timeout, network error, 401/403/413/5xx, an answer that is not the
contract), so the pipeline never has to catch anything and labels the suggestion ungrounded.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass(frozen=True)
class Evidence:
    repository: str
    commit: str
    path: str
    line_start: int
    line_end: int


@dataclass(frozen=True)
class Fact:
    subject: str
    predicate: str
    value: dict
    kind: str
    evidence: List[Evidence] = field(default_factory=list)


@dataclass(frozen=True)
class Exception_:
    subject: str
    value: dict
    evidence: List[Evidence] = field(default_factory=list)


@dataclass(frozen=True)
class Convention:
    subject: str
    repository: str
    predicate: str
    value: dict
    kind: str
    support: int
    total: int
    exceptions: List[Exception_] = field(default_factory=list)
    evidence: List[Evidence] = field(default_factory=list)


@dataclass(frozen=True)
class IndexEntry:
    repository: str
    indexed_at: str
    indexed_commit: str
    stale: bool
    reasons: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class Position:
    offset: int
    line: int
    column: int


@dataclass(frozen=True)
class Violation:
    identifier: str
    position: Position
    rule: str
    role: str
    expected: str
    message: str
    convention: str
    support: int
    total: int
    evidence: List[Evidence] = field(default_factory=list)


@dataclass(frozen=True)
class FactsResult:
    subject: str
    status: str  # "ok" | "not_found"
    facts: List[Fact]
    conventions: List[Convention]
    index: List[IndexEntry]
    stale: bool


@dataclass(frozen=True)
class ValidateResult:
    subject: Optional[str]
    status: str  # "ok" | "not_found"
    valid: Optional[bool]  # None: nothing to check against
    violations: List[Violation]
    index: List[IndexEntry]
    stale: bool


@dataclass(frozen=True)
class ClaimSource:
    type: str  # "doc" | "issue" | ...
    id: str
    project_id: str = ""
    field: str = ""
    offset_start: Optional[int] = None
    offset_end: Optional[int] = None


@dataclass(frozen=True)
class ConflictSide:
    role: str  # "claim" | "fact"
    predicate: str
    value: dict
    source: Optional[ClaimSource] = None  # claim sides
    quote: str = ""  # claim sides
    evidence: List[Evidence] = field(default_factory=list)  # fact sides


@dataclass(frozen=True)
class Conflict:
    kind: str  # "claim_vs_fact" | "claim_vs_claim"
    subject: str
    predicate: str
    sides: List[ConflictSide]
    possibly_stale: bool = False


@dataclass(frozen=True)
class ConflictsResult:
    subject: str
    conflicts: List[Conflict]
    truncated: bool = False


@dataclass(frozen=True)
class Unavailable:
    """The knowledge could not be had; reason is a short code, never content."""
    reason: str


@dataclass(frozen=True)
class LearnStored:
    """Mnemosyne took the outcome (202); duplicate is true when it had the same one already."""
    duplicate: bool = False


FactsAnswer = Union[FactsResult, Unavailable]
LearnAnswer = Union[LearnStored, Unavailable]
ValidateAnswer = Union[ValidateResult, Unavailable]
ConflictsAnswer = Union[ConflictsResult, Unavailable]
