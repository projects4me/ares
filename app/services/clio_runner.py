"""
The Clio request queue: accepted requests wait in one bounded async queue and a few
workers run them, one run per request id.

submit() never waits: it queues the request, or says the queue is full or the runner is
not running, so the caller can answer at once (202 or 503). Its keyword options (announce_running)
are passed on to the run. A request id already waiting
or running is accepted again without a second run, so Gaia may safely retry. stop()
cancels the runs in progress (each reports itself stopped) and hands each waiting one
to on_dropped (which reports it stopped too).
"""

import asyncio
import logging
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

from app.schemas.clio import ClioRequest

logger = logging.getLogger(__name__)

STOP_DEADLINE_SECONDS = 15.0

Run = Callable[..., Awaitable[None]]  # (request, **options)
Dropped = Callable[[ClioRequest], Awaitable[None]]


class Submitted(str, Enum):
    QUEUED = "queued"
    ALREADY_QUEUED = "already_queued"
    FULL = "full"
    NOT_RUNNING = "not_running"


class ClioRunner:
    """Owns which Clio requests wait and the workers that run them."""

    def __init__(self, run: Run, max_size: int, concurrency: int,
                 on_dropped: Optional[Dropped] = None, close: Optional[Callable[[], Awaitable[None]]] = None):
        self._run = run
        self._on_dropped = on_dropped
        self._close = close
        self._queue: "asyncio.Queue[Tuple[ClioRequest, Dict[str, Any]]]" = asyncio.Queue(max_size)
        self._concurrency = concurrency
        self._known: Set[str] = set()
        self._workers: List[asyncio.Task] = []

    @property
    def running(self) -> bool:
        return bool(self._workers)

    def start(self) -> None:
        if not self._workers:
            self._workers = [asyncio.create_task(self._work(), name=f"clio-worker-{n}")
                             for n in range(self._concurrency)]

    async def stop(self) -> None:
        """Cancel the runs, drop the waiting requests, then close what the runs used."""
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []
        dropped = []
        while not self._queue.empty():
            dropped.append(self._queue.get_nowait()[0])
            self._queue.task_done()
        self._known.clear()
        if dropped:
            logger.warning("Clio stopped with %s requests still waiting", len(dropped))
        if self._on_dropped and dropped:
            try:
                await asyncio.wait_for(self._drop_all(dropped), STOP_DEADLINE_SECONDS)
            except asyncio.TimeoutError:
                logger.error("Clio stopped before it could report %s dropped requests", len(dropped))
        if self._close:
            # After the cancelled and dropped runs reported themselves stopped.
            try:
                await self._close()
            except Exception as e:
                logger.error("Could not close the Clio gateway: %s", type(e).__name__)

    async def _drop_all(self, dropped: List[ClioRequest]) -> None:
        results = await asyncio.gather(*(self._on_dropped(r) for r in dropped), return_exceptions=True)
        for request, result in zip(dropped, results):
            if isinstance(result, Exception):
                logger.error("Could not drop Clio request %s: %s", request.requestId, type(result).__name__)

    def submit(self, request: ClioRequest, **options: Any) -> Submitted:
        if not self._workers:
            return Submitted.NOT_RUNNING
        if request.requestId in self._known:
            return Submitted.ALREADY_QUEUED
        try:
            self._queue.put_nowait((request, options))
        except asyncio.QueueFull:
            logger.warning("The Clio queue is full; request %s is refused", request.requestId)
            return Submitted.FULL
        self._known.add(request.requestId)
        return Submitted.QUEUED

    def is_active(self, request_id: str) -> bool:
        """Whether the request is waiting or running."""
        return request_id in self._known

    async def join(self) -> None:
        """Wait until every queued request has run."""
        await self._queue.join()

    async def _work(self) -> None:
        while True:
            request, options = await self._queue.get()
            try:
                await self._run(request, **options)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                # Only the type: the message or traceback could hold the prompt.
                logger.error("Clio request %s could not be run: %s", request.requestId, type(e).__name__)
            finally:
                self._known.discard(request.requestId)
                self._queue.task_done()
