"""
Clio's proactive gate (D-004, D-009): one call to a small model that decides whether to act on a candidate change
and how, with its answer checked in code (clio_gate_check) before anything is written.

The model is the `gate` role of the agent's modelConfig (D-007: `models.gate`, else `model`, else CLIO_MODEL),
called through the base adapter on the run's UsageMeter, so the gate's tokens and cost are part of the run's usage
the handler reports on the row. Doc text is untrusted input: it goes into the prompt in tags the system prompt
marks as data, and is never logged.

A model failure raises ClioModelError (the run fails as any model failure does); an answer the check refuses,
including one that cannot be parsed, is a GateDeclined.

Env:
- CLIO_GATE_MAX_TOKENS: token limit of the gate's call (default 400; the answer is a small JSON object, and a cut-off
  one cannot be parsed, so it declines)
- CLIO_GATE_MAX_BLOCK_CHARS: characters of one block's text in the prompt (default 2000)

Every list in the prompt is capped at ITEMS_MAX entries and every title at TITLE_CHARS_MAX characters, with its
whitespace collapsed so it stays one line.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

from app.adapters.base_ai_adapter import BaseAIAdapter
from app.schemas.clio_gate import GateBlock, GateDeclined, GateInput, GateOutcome
from app.services import docs_prompts
from app.services.clio_gate_check import GateCheck
from app.services.clio_settings import GATE
from app.services.clio_usage import UsageMeter

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 400
DEFAULT_MAX_BLOCK_CHARS = 2000
ITEMS_MAX = 50
TITLE_CHARS_MAX = 200


@dataclass(frozen=True)
class GateLimits:
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_block_chars: int = DEFAULT_MAX_BLOCK_CHARS

    @classmethod
    def from_env(cls) -> "GateLimits":
        return cls(_positive_int("CLIO_GATE_MAX_TOKENS", DEFAULT_MAX_TOKENS),
                   _positive_int("CLIO_GATE_MAX_BLOCK_CHARS", DEFAULT_MAX_BLOCK_CHARS))


class ClioGate:
    def __init__(self, adapter: BaseAIAdapter, check: Optional[GateCheck] = None,
                 limits: Optional[GateLimits] = None):
        self._adapter = adapter
        self._check = check or GateCheck.from_env()
        self._limits = limits or GateLimits.from_env()

    async def decide(self, gate_input: GateInput, meter: UsageMeter) -> GateOutcome:
        """Asks the gate model once (its usage goes to the run's meter) and returns the checked answer.
        Raises ClioModelError when the model call fails."""
        reply = ""
        async for delta in meter.stream(self._adapter, [{"role": "user", "content": self._message(gate_input)}],
                                        role=GATE, system=docs_prompts.GATE_SYSTEM,
                                        max_tokens=self._limits.max_tokens):
            reply += delta
        outcome = self._check.check(reply, gate_input)
        if isinstance(outcome, GateDeclined):
            logger.info("Clio gate: no action (%s)", outcome.reason)
        return outcome

    def _message(self, gate_input: GateInput) -> str:
        return docs_prompts.gate_message(
            changed=[self._block(b) for b in gate_input.changed[:ITEMS_MAX]],
            neighbours=[self._block(b) for b in gate_input.neighbours[:ITEMS_MAX]],
            violations=list(gate_input.violations[:ITEMS_MAX]),
            pending=[_line(s.title, TITLE_CHARS_MAX) for s in gate_input.pending[:ITEMS_MAX]],
            rejected=[_line(s.title, TITLE_CHARS_MAX) for s in gate_input.rejected[:ITEMS_MAX]],
            targets=list(gate_input.allowed_block_ids[:ITEMS_MAX]),
        )

    def _block(self, block: GateBlock):
        return block.block_id, _line(block.text, self._limits.max_block_chars)


def _line(text: str, limit: int) -> str:
    """The text on one line, cut to limit characters."""
    return " ".join(text.split())[:limit]


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name) or default)
    except ValueError:
        return default
    return value if value > 0 else default
