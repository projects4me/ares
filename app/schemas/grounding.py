"""
What Clio's grounding hands its callers (Clio D-005): the workspace knowledge a writer works from, the outcome of
checking one draft, and the grounding result of one suggestion.

A suggestion is grounded only when nothing got in the way; every reason it is not is one of REASONS, a short
code that never holds content.
"""

from dataclasses import dataclass, field
from typing import List, Tuple

from app.schemas.knowledge import Evidence

UNAVAILABLE = "unavailable"          # Mnemosyne could not be had (no URL, timeout, refusal, not the contract)
NOTHING_VISIBLE = "nothing_visible"  # not_found with no facts and no conventions, or nothing to validate against
STALE = "stale"                      # the index behind an answer is stale
VIOLATION_LEFT = "violation_left"    # the draft still breaks a convention after the one rewrite
REASONS = (UNAVAILABLE, NOTHING_VISIBLE, STALE, VIOLATION_LEFT)


@dataclass(frozen=True)
class Knowledge:
    """The facts and conventions for a writer's prompt, rendered as one <knowledge> block (empty: none)."""

    block: str = ""
    sources: Tuple[Evidence, ...] = ()
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class GroundingResult:
    grounded: bool
    reasons: Tuple[str, ...] = ()
    sources: Tuple[Evidence, ...] = ()


@dataclass(frozen=True)
class CheckedDraft:
    """The draft to use (the rewrite when there was one) and its grounding result."""

    html: str
    result: GroundingResult
    rewritten: bool = False


def grounding_result(reasons: List[str], sources: List[Evidence]) -> GroundingResult:
    """Grounded when there is no reason against it; reasons and sources keep their first-seen order, once each."""
    unique_reasons = tuple(dict.fromkeys(reasons))
    return GroundingResult(grounded=not unique_reasons, reasons=unique_reasons,
                           sources=tuple(dict.fromkeys(sources)))


@dataclass
class EvidenceCounts:
    """How many suggestions were grounded, and how often each reason left one ungrounded."""

    grounded: int = 0
    ungrounded: int = 0
    reasons: dict = field(default_factory=lambda: {reason: 0 for reason in REASONS})
