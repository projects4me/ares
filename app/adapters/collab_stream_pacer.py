"""
Client-side pacing of `stream.update` (hermes collab/docs/agent-intents-contract.md §1.5): at most
maxStreamUpdatesPerSecond updates per stream are sent. An update that arrives before its stream's next
turn waits for it; when a newer update arrives meanwhile, the older one is dropped (an update replaces the
whole content, so only the newest matters) and its caller is told it was coalesced. Cancelling an update
cancels only it: what it overtook is not sent again.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, TypeVar

T = TypeVar("T")


@dataclass
class _StreamTurn:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    latest: int = 0
    next_at: float = 0.0


class StreamPacer:
    """Owns when each stream may send its next update."""

    def __init__(self, per_second: int, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self._interval = 1.0 / max(1, per_second)
        self._clock = clock
        self._sleep = sleep
        self._turns: Dict[str, _StreamTurn] = {}

    async def run(self, stream_id: str, send: Callable[[], Awaitable[T]]) -> "tuple[bool, T | None]":
        """Calls send() at the stream's next turn and returns (True, its result), or (False, None) when a newer
        update for the stream overtook this one while it waited."""
        turn = self._turns.setdefault(stream_id, _StreamTurn())
        turn.latest += 1
        mine = turn.latest
        async with turn.lock:
            if turn.latest != mine:
                return False, None
            delay = turn.next_at - self._clock()
            if delay > 0:
                await self._sleep(delay)
            if turn.latest != mine:
                return False, None
            turn.next_at = self._clock() + self._interval
            # Sent and answered under the lock, so no update outlives its caller or overtakes another of the stream.
            return True, await send()

    def forget(self, stream_id: str) -> None:
        """Drops a stream that ended."""
        self._turns.pop(stream_id, None)
