"""
The check of the proactive gate's answer (Clio D-004): code, not the model, has the last word on whether Clio acts.

An answer is refused when it is not the JSON asked for (unparseable means no action), when it says to wait, when
its target is not a block the proactive policy allows, when it duplicates a pending section (same title, or a
revise of a block a pending suggestion already targets), when it repeats a section the person rejected in this
doc (same title, or a revise of a block a rejected suggestion targeted), or when its confidence is under the bar.
Titles compare case-, space- and punctuation-blind; a title with no letter or digit is unparseable. A title or
intent longer than its limit is cut to it.

Env:
- CLIO_GATE_MIN_CONFIDENCE: the lowest confidence the gate may act on, above 0 and at most 1 (default 0.7)
"""

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from app.schemas.clio_gate import (
    ACTION_REVISE, DECLINED_DISALLOWED_TARGET, DECLINED_DUPLICATE, DECLINED_LOW_CONFIDENCE, DECLINED_REJECTED,
    DECLINED_UNPARSEABLE, DECLINED_WAIT, GATE_ACTIONS, GateAct, GateAnswer, GateDeclined, GateInput, GateOutcome,
    GateSection)
from app.services.model_output import strip_code_fence

DEFAULT_MIN_CONFIDENCE = 0.7
TITLE_MAX = 200
INTENT_MAX = 1000

_NOT_WORD = re.compile(r"[\W_]+")


@dataclass(frozen=True)
class GateCheck:
    min_confidence: float = DEFAULT_MIN_CONFIDENCE

    @classmethod
    def from_env(cls) -> "GateCheck":
        try:
            value = float(os.getenv("CLIO_GATE_MIN_CONFIDENCE") or DEFAULT_MIN_CONFIDENCE)
        except ValueError:
            value = DEFAULT_MIN_CONFIDENCE
        return cls(value if 0 < value <= 1 else DEFAULT_MIN_CONFIDENCE)

    def check(self, reply: str, gate_input: GateInput) -> GateOutcome:
        """The model's raw reply, as an answer to act on or the reason not to."""
        data = _json_object(reply)
        if data is None or not isinstance(data.get("act"), bool):
            return GateDeclined(DECLINED_UNPARSEABLE)
        if not data["act"]:
            return GateDeclined(DECLINED_WAIT)
        answer = _answer(data)
        if answer is None:
            return GateDeclined(DECLINED_UNPARSEABLE)
        reason = self._refusal(answer, gate_input)
        return GateDeclined(reason) if reason else GateAct(answer)

    def _refusal(self, answer: GateAnswer, gate_input: GateInput) -> Optional[str]:
        if answer.target_block_id not in gate_input.allowed_block_ids:
            return DECLINED_DISALLOWED_TARGET
        if _repeats(answer, gate_input.rejected):
            return DECLINED_REJECTED
        if _repeats(answer, gate_input.pending):
            return DECLINED_DUPLICATE
        if answer.confidence < self.min_confidence:
            return DECLINED_LOW_CONFIDENCE
        return None


def _repeats(answer: GateAnswer, sections: Iterable[GateSection]) -> bool:
    """The answer has a section's title, or revises the block a section targets."""
    title = _title_key(answer.title)
    for section in sections:
        if _title_key(section.title) == title:
            return True
        if answer.action == ACTION_REVISE and section.block_id == answer.target_block_id:
            return True
    return False


def _json_object(reply: str) -> Optional[dict]:
    try:
        data = json.loads(strip_code_fence(reply or "").strip())
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _answer(data: dict) -> Optional[GateAnswer]:
    """The answer when every field has its type and range, else None."""
    action, target = data.get("action"), data.get("targetBlockId")
    title, intent = _text(data.get("title"), TITLE_MAX), _text(data.get("intent"), INTENT_MAX)
    confidence = data.get("confidence")
    if action not in GATE_ACTIONS or not isinstance(target, str) or not _title_key(title) or not intent:
        return None
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None
    if isinstance(confidence, float) and not math.isfinite(confidence):
        return None
    if not 0 <= confidence <= 1:  # an int compares exactly, however large
        return None
    return GateAnswer(action, target, title, intent, float(confidence))


def _text(value: Any, limit: int) -> str:
    """The text with its whitespace collapsed, cut to limit characters; empty when it is not a string."""
    return " ".join(value.split())[:limit].strip() if isinstance(value, str) else ""


def _title_key(title: str) -> str:
    return _NOT_WORD.sub(" ", title.casefold()).strip()
