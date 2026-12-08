"""
What Clio's proactive gate (D-004, D-009) decides on and what comes of it.

- GateInput: the changed blocks, their neighbours, Mnemosyne's validate violations of what is written, the doc's
  pending and rejected sections, and the blocks the proactive policy allows (ProactiveDecision.block_ids).
- GateAnswer: the model's answer once code accepted it (clio_gate_check).
- GateAct / GateDeclined: the gate's outcome. A decline is normal, not an error: the run handler closes the row
  as ended with no suggestion (D-009); its reason is for logs only.

The gate, its check and the run handler all use these, so they live outside all three.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

from app.schemas.knowledge import Violation

ACTION_CREATE = "create"  # a new section after the target block
ACTION_REVISE = "revise"  # a rewrite of the target block
GATE_ACTIONS = (ACTION_CREATE, ACTION_REVISE)

# Why the gate does not act.
DECLINED_WAIT = "wait"  # the model said not to act
DECLINED_UNPARSEABLE = "unparseable"  # the answer is not the JSON shape asked for
DECLINED_DISALLOWED_TARGET = "disallowed_target"  # the target is not a block the policy allows
DECLINED_DUPLICATE = "duplicate"  # a pending suggestion already covers it
DECLINED_REJECTED = "rejected"  # the person rejected this section in this doc
DECLINED_LOW_CONFIDENCE = "low_confidence"  # under CLIO_GATE_MIN_CONFIDENCE


@dataclass(frozen=True)
class GateBlock:
    """One block of the doc as plain text."""

    block_id: str
    text: str


@dataclass(frozen=True)
class GateSection:
    """A section suggested in this doc that is pending or was rejected; block_id is the block it targets, when
    known."""

    title: str
    block_id: Optional[str] = None


@dataclass(frozen=True)
class GateInput:
    changed: Tuple[GateBlock, ...]
    allowed_block_ids: Tuple[str, ...]
    neighbours: Tuple[GateBlock, ...] = ()
    violations: Tuple[Violation, ...] = ()
    pending: Tuple[GateSection, ...] = ()
    rejected: Tuple[GateSection, ...] = ()


@dataclass(frozen=True)
class GateAnswer:
    action: str
    target_block_id: str
    title: str
    intent: str
    confidence: float


@dataclass(frozen=True)
class GateAct:
    answer: GateAnswer


@dataclass(frozen=True)
class GateDeclined:
    reason: str


GateOutcome = Union[GateAct, GateDeclined]
