"""
Which observed changes have settled (Clio D-008): per doc, per person, per block, a change is settled when its
block has not changed for CLIO_PROACTIVE_SETTLE_SECONDS. A block changed within the window is being typed in
and its change waits. Pure in-memory bookkeeping on an injected clock; no model, network or database.

Env: CLIO_PROACTIVE_SETTLE_SECONDS (default 3)
"""

import math
import os
import time
from typing import Callable, Dict, List, Set, Tuple

from app.schemas.clio_observe import ObservedChange

DEFAULT_SETTLE_SECONDS = 3.0


def settle_seconds_from_env() -> float:
    try:
        value = float(os.getenv("CLIO_PROACTIVE_SETTLE_SECONDS") or DEFAULT_SETTLE_SECONDS)
    except ValueError:
        return DEFAULT_SETTLE_SECONDS
    return value if math.isfinite(value) and value > 0 else DEFAULT_SETTLE_SECONDS


class ChangeSettler:
    def __init__(self, settle_seconds: float = DEFAULT_SETTLE_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._window = settle_seconds
        self._clock = clock
        self._latest: Dict[Tuple[str, str], Dict[str, ObservedChange]] = {}  # (doc, person) -> block -> change
        self._seen: Dict[Tuple[str, str], Dict[str, float]] = {}  # last time each block changed

    def observe(self, doc_id: str, change: ObservedChange) -> None:
        key = (doc_id, change.by)
        self._latest.setdefault(key, {})[change.block_id] = change
        self._seen.setdefault(key, {})[change.block_id] = self._clock()  # the settler's own clock stamps arrival

    def typing_blocks(self, doc_id: str, person: str) -> Set[str]:
        """Blocks of this person changed within the window."""
        now = self._clock()
        return {block for block, at in self._seen.get((doc_id, person), {}).items() if now - at < self._window}

    def take_settled(self, doc_id: str, person: str) -> List[ObservedChange]:
        """The person's settled changes, removed from the waiting set; the ones still being typed in stay."""
        key = (doc_id, person)
        waiting = self._latest.get(key, {})
        typing = self.typing_blocks(doc_id, person)
        settled = [change for block, change in waiting.items() if block not in typing]
        for change in settled:
            del waiting[change.block_id]
            self._seen[key].pop(change.block_id, None)
        if not waiting:
            self._latest.pop(key, None)
            self._seen.pop(key, None)
        return settled

    def forget(self, doc_id: str, person: str) -> None:
        """Drops the person's waiting changes on the doc (its observe session ended)."""
        self._latest.pop((doc_id, person), None)
        self._seen.pop((doc_id, person), None)
