"""
Collab gateway: observe sessions for Clio's proactive mode (hermes collab/docs/agent-intents-contract.md §1.12,
Hermes D-036; Clio D-008). It implements services.collab_watch_ports.ObserveConnector.

- CollabObserveClient.observe(doc_id, agent_id): a read-only session on the doc with the agent's delegated token
  (over adapters.collab_intents), no Docassist request.
- CollabObserveFeed: hands the feed on as schemas.clio_observe events (mapped by adapters.collab_observe_feed) and
  ends the session after CLIO_OBSERVE_IDLE_SECONDS without people's edits (`stop` done), or when the server stops
  it (`stopped`: ai_mode, unloaded, access_lost, …) or the socket closes.

Logs carry session ids, doc ids, reasons and codes only: never the token or doc content.

Env: CLIO_OBSERVE_IDLE_SECONDS (default 60).
"""

import asyncio
import logging
import math
import os
import time
from typing import AsyncIterator, Callable, Optional

from app.adapters.collab_intents import CollabIntentsClient, CollabIntentsSession
from app.adapters.collab_observe_feed import batch_of, snapshot_of
from app.schemas import collab_errors as errors
from app.schemas.clio_observe import ObserveEvent
from app.schemas.collab_doc_view import DocView
from app.schemas.collab_intents import Closed, Stopped

logger = logging.getLogger(__name__)

DEFAULT_IDLE_SECONDS = 60.0
END_IDLE = "idle"
END_STOPPED = "stopped"
END_CLOSED = "closed"
_END = object()


def idle_seconds_from_env() -> float:
    try:
        value = float(os.getenv("CLIO_OBSERVE_IDLE_SECONDS") or DEFAULT_IDLE_SECONDS)
    except ValueError:
        return DEFAULT_IDLE_SECONDS
    return value if math.isfinite(value) and value > 0 else DEFAULT_IDLE_SECONDS


class CollabObserveClient:
    """Opens observe sessions through the intents client (which owns the connection and the agent tokens)."""

    def __init__(self, intents: CollabIntentsClient, idle_seconds: float = DEFAULT_IDLE_SECONDS,
                 clock: Callable[[], float] = time.monotonic):
        if not (math.isfinite(idle_seconds) and idle_seconds > 0):
            raise ValueError("idle_seconds must be a positive number")
        self._intents = intents
        self._idle_seconds = idle_seconds
        self._clock = clock

    @classmethod
    def from_env(cls, intents: CollabIntentsClient) -> "CollabObserveClient":
        return cls(intents, idle_seconds_from_env())

    async def observe(self, doc_id: str, agent_id: str) -> "CollabObserveFeed":
        feed = CollabObserveFeed(doc_id, self._idle_seconds, self._clock)
        session = await self._intents.observe(doc_id, agent_id, feed.receive)
        feed.attach(session)
        return feed


class CollabObserveFeed:
    """One observe session: the mapped events queue, the idle timer and the end."""

    def __init__(self, doc_id: str, idle_seconds: float, clock: Callable[[], float] = time.monotonic):
        self._doc_id = doc_id
        self._idle_seconds = idle_seconds
        self._clock = clock
        self._events: "asyncio.Queue" = asyncio.Queue()
        self._last_activity = clock()
        self._session: Optional[CollabIntentsSession] = None
        self._end_reason: Optional[str] = None
        self._tasks: list = []
        self._stopping: Optional[asyncio.Task] = None

    @property
    def doc_id(self) -> str:
        return self._doc_id

    @property
    def closed(self) -> bool:
        return self._session is None or self._session.closed

    @property
    def end_reason(self) -> Optional[str]:
        return self._end_reason

    async def events(self) -> AsyncIterator[ObserveEvent]:
        while True:
            event = await self._events.get()
            if event is _END:
                self._events.put_nowait(_END)  # a later iteration ends at once too
                return
            yield event

    async def stop(self) -> None:
        if self._session is None or self._session.closed:
            return
        self._end_with(END_STOPPED)
        await self._stop_once()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    # --- wiring -----------------------------------------------------------------------------------------------

    def receive(self, frame: dict, view: DocView) -> None:
        """The session's feed listener: maps each frame and queues the event; people's edits reset the idle timer."""
        if frame.get("type") == "snapshot":
            self._events.put_nowait(snapshot_of(self._doc_id, frame, view))
            return
        batch = batch_of(self._doc_id, frame, view)
        if batch is not None:
            self._last_activity = self._clock()
            self._events.put_nowait(batch)

    def attach(self, session: CollabIntentsSession) -> None:
        """Starts watching the opened session for its end and for idleness."""
        self._session = session
        self._last_activity = self._clock()
        self._tasks = [asyncio.create_task(self._watch_end(), name=f"clio-observe-end-{self._doc_id}"),
                       asyncio.create_task(self._watch_idle(), name=f"clio-observe-idle-{self._doc_id}")]

    async def _watch_end(self) -> None:
        while True:
            event = await self._session.next_event()
            if isinstance(event, Stopped):
                self._end_with(event.reason or END_STOPPED)
            elif isinstance(event, Closed):
                self._end_with(END_CLOSED)
                break
        logger.info("collab: observe session %s on doc %s ended (%s)", self._session.ready.session_id,
                    self._doc_id, self._end_reason)
        for task in self._tasks:
            if task is not asyncio.current_task():
                task.cancel()
        self._events.put_nowait(_END)

    async def _watch_idle(self) -> None:
        while not self._session.closed:
            remaining = self._last_activity + self._idle_seconds - self._clock()
            if remaining <= 0:
                self._end_with(END_IDLE)
                await self._stop_once()
                return
            await asyncio.sleep(remaining)

    async def _stop_once(self) -> None:
        """One `stop` per session, shielded so cancelling the idle task cannot cut it short."""
        if self._stopping is None:
            self._stopping = asyncio.create_task(self._stop_session(), name=f"clio-observe-stop-{self._doc_id}")
        await asyncio.shield(self._stopping)

    async def _stop_session(self) -> None:
        try:
            await self._session.stop("done")
        except errors.CollabError as error:
            logger.info("collab: observe session on doc %s stop failed (%s)", self._doc_id, error.code)
            await self._session.aclose()

    def _end_with(self, reason: str) -> None:
        if self._end_reason is None:
            self._end_reason = reason
