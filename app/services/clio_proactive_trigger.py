"""
Clio's proactive trigger (Clio D-004, D-008): ties the watch, the observe sessions, the first pass, the ledger and
the starter together.

1. An activity ping (a doc in `mine` or `everywhere`) opens an observe session on the doc as its acting agent, or
   keeps the open one; a paused doc, a doc without proactive config (AI off, no agent) and a ping in any other
   mode open nothing. One session per doc.
2. People's changes from the feed wait in the settler, per person; every tick the settled ones go to the first
   pass (ProactiveRules) with the blocks still being typed in and the blocks inside pending suggestions.
3. A candidate passes the ledger checks (the person has room for one more open suggestion, the doc is not paused)
   and becomes a ProactiveTrigger: the passing blocks with their authors and hashes from the feed, and the agent,
   modelConfig and provider from the doc's config. Then ProactiveStarter.start.
4. One run in flight per doc and person: while the person's last run is starting, waiting or running, their
   settled changes keep waiting. A `doc_budget` refusal pauses the doc in the ledger (until the next UTC midnight)
   and ends its session; other refusals are only logged.

Nothing here raises out of run(): a failure is logged by type only, and the next ping tries again.

Env: CLIO_PROACTIVE_TICK_SECONDS (how often settled changes are checked; default the settle window,
CLIO_PROACTIVE_SETTLE_SECONDS).
"""

import asyncio
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, FrozenSet, Optional, Protocol, Set, Tuple, Union

from app.schemas.clio_observe import ActivityPing, ObservedBatch, ObservedSnapshot
from app.schemas.clio_proactive import (
    NOT_STARTED_REFUSED, PROACTIVE_MODES, ProactiveDocConfig, ProactiveNotStarted, ProactiveStarted,
    ProactiveTrigger)
from app.services.clio_proactive_config import ProactiveDocConfigPort
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_rules import ProactiveRules
from app.services.clio_settle import ChangeSettler
from app.services.collab_watch_ports import ActivitySource, ObserveConnector, ObserveFeed

logger = logging.getLogger(__name__)

DOC_BUDGET = "doc_budget"
_STARTING = object()  # the in-flight mark while start() has not answered yet


class Starter(Protocol):
    """services.clio_proactive_starter.ProactiveStarter."""

    async def start(self, trigger: ProactiveTrigger) -> Union[ProactiveStarted, ProactiveNotStarted]: ...


def tick_seconds_from_env(default: float) -> float:
    try:
        value = float(os.getenv("CLIO_PROACTIVE_TICK_SECONDS") or default)
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


@dataclass
class _Session:
    project_id: str
    config: ProactiveDocConfig
    feed: Optional[ObserveFeed] = None
    people: Set[str] = field(default_factory=set)  # people with changes waiting in the settler
    pending: FrozenSet[str] = frozenset()  # blocks inside pending suggestions, as the feed last said


class ClioProactiveTrigger:
    """Owns the observe sessions and the per-person in-flight runs of Clio's proactive mode."""

    def __init__(self, activity: ActivitySource, observer: ObserveConnector, config: ProactiveDocConfigPort,
                 ledger: ProactiveLedger, rules: ProactiveRules, settler: ChangeSettler, starter: Starter,
                 is_active: Callable[[str], bool], tick_seconds: float,
                 close: Optional[Callable[[], Awaitable[None]]] = None):
        """is_active(request_id): whether the runner still has the run waiting or running (ClioRunner.is_active)."""
        self._activity = activity
        self._observer = observer
        self._config = config
        self._ledger = ledger
        self._rules = rules
        self._settler = settler
        self._starter = starter
        self._is_active = is_active
        self._tick_seconds = tick_seconds
        self._close = close
        self._sessions: Dict[str, _Session] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._in_flight: Dict[Tuple[str, str], object] = {}  # (doc, person) -> request id, _STARTING until known
        self._main: Optional[asyncio.Task] = None

    @property
    def running(self) -> bool:
        return self._main is not None and not self._main.done()

    def observing(self, doc_id: str) -> bool:
        return doc_id in self._sessions

    def start(self) -> None:
        if not self.running:
            self._main = asyncio.create_task(self._watch(), name="clio-proactive-watch")

    async def stop(self) -> None:
        """Stops the watch and every session, then closes what they used."""
        tasks = [task for task in (self._main, *self._tasks.values()) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._main = None
        self._tasks.clear()
        self._sessions.clear()
        self._in_flight.clear()
        if self._close:
            try:
                await self._close()
            except Exception as e:
                logger.error("Could not close the Clio proactive gateways: %s", type(e).__name__)

    async def _watch(self) -> None:
        try:
            async for ping in self._activity.pings():
                self.on_activity(ping)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("The Clio proactive watch ended: %s", type(e).__name__)

    def on_activity(self, ping: ActivityPing) -> None:
        """Opens an observe session on the doc unless one is open, the doc is paused or not in a proactive mode."""
        if ping.ai_mode not in PROACTIVE_MODES:
            task = self._tasks.get(ping.doc_id)
            if task is not None:
                task.cancel()  # the doc left proactive mode: its session ends and stops the feed
            return
        if ping.doc_id in self._tasks:
            return
        if self._ledger.is_paused(ping.doc_id):
            return
        self._tasks[ping.doc_id] = asyncio.create_task(self._observe(ping.doc_id, ping.project_id),
                                                       name=f"clio-proactive-{ping.doc_id}")

    async def _observe(self, doc_id: str, project_id: str) -> None:
        ticker: Optional[asyncio.Task] = None
        try:
            config = await self._config.config_for(doc_id, project_id)
            if config is None:
                return
            try:
                feed = await self._observer.observe(doc_id, config.agent_id)
            except Exception as e:
                logger.info("Clio could not observe doc %s: %s", doc_id, type(e).__name__)
                return
            session = self._sessions[doc_id] = _Session(project_id, config, feed)
            ticker = asyncio.create_task(self._tick(doc_id), name=f"clio-proactive-tick-{doc_id}")
            async for event in feed.events():
                self._receive(session, event)
            logger.info("Clio stopped observing doc %s (%s)", doc_id, feed.end_reason)
        except asyncio.CancelledError:
            await self._stop_feed(doc_id)
            raise
        except Exception as e:
            logger.error("Clio's observe session on doc %s failed: %s", doc_id, type(e).__name__)
            await self._stop_feed(doc_id)
        finally:
            if ticker is not None:
                ticker.cancel()
                await asyncio.gather(ticker, return_exceptions=True)
            self._forget(doc_id)

    def _receive(self, session: _Session, event) -> None:
        if isinstance(event, (ObservedSnapshot, ObservedBatch)):
            session.pending = event.pending_block_ids
        if isinstance(event, ObservedBatch):
            for change in event.changes:
                self._settler.observe(event.doc_id, change)
                session.people.add(change.by)

    async def _tick(self, doc_id: str) -> None:
        while True:
            await asyncio.sleep(self._tick_seconds)
            try:
                await self.check_settled(doc_id)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error("Clio's first pass on doc %s failed: %s", doc_id, type(e).__name__)

    async def check_settled(self, doc_id: str) -> None:
        """Hands each person's settled changes on the doc to the first pass, and a candidate to the starter."""
        session = self._sessions.get(doc_id)
        if session is None:
            return
        for person in sorted(session.people):
            if self._ledger.is_paused(doc_id):
                return
            if self._has_run_in_flight(doc_id, person):
                continue  # the changes wait for the run to end
            if not self._ledger.has_room(doc_id, person, session.config.open_per_person):
                continue  # the changes wait until one of the person's suggestions is decided
            settled = self._settler.take_settled(doc_id, person)
            if not self._settler.typing_blocks(doc_id, person) and not settled:
                session.people.discard(person)
            if not settled:
                continue
            typing = frozenset().union(*(self._settler.typing_blocks(doc_id, other) for other in session.people))
            candidate = await self._rules.check(doc_id, person, session.config.agent_id, settled, typing,
                                                session.pending)
            if candidate is None:
                continue
            blocks = {change.block_id: change.authors for change in candidate.changes}
            hashes = {change.block_id: change.hash for change in candidate.changes}
            trigger = ProactiveTrigger(doc_id, session.project_id, session.config.agent_id, person, blocks,
                                       session.config.model_config, session.config.provider, hashes)
            await self._start(trigger)

    async def _start(self, trigger: ProactiveTrigger) -> None:
        key = (trigger.doc_id, trigger.triggered_by)
        self._in_flight[key] = _STARTING
        try:
            result = await self._starter.start(trigger)
        except BaseException:
            self._in_flight.pop(key, None)
            raise
        if isinstance(result, ProactiveStarted):
            self._in_flight[key] = result.request_id
            return
        self._in_flight.pop(key, None)
        if result.reason == NOT_STARTED_REFUSED and result.detail == DOC_BUDGET:
            self._ledger.pause(trigger.doc_id)
            await self._stop_feed(trigger.doc_id)
        else:
            logger.info("No proactive run on doc %s: %s %s", trigger.doc_id, result.reason, result.detail)

    def _has_run_in_flight(self, doc_id: str, person: str) -> bool:
        request_id = self._in_flight.get((doc_id, person))
        if request_id is None:
            return False
        if request_id == _STARTING or self._is_active(request_id):
            return True
        del self._in_flight[(doc_id, person)]
        return False

    async def _stop_feed(self, doc_id: str) -> None:
        session = self._sessions.get(doc_id)
        if session is None or session.feed is None:
            return
        try:
            await session.feed.stop()
        except Exception as e:
            logger.warning("Could not stop observing doc %s: %s", doc_id, type(e).__name__)

    def _forget(self, doc_id: str) -> None:
        """Drops the doc's session and its waiting changes, and the in-flight marks of runs that ended."""
        session = self._sessions.pop(doc_id, None)
        self._tasks.pop(doc_id, None)
        if session is not None:
            for person in session.people:
                self._settler.forget(doc_id, person)
        for key in [key for key in self._in_flight if key[0] == doc_id]:
            self._has_run_in_flight(*key)  # drops the marks of runs that ended; a run still going stays marked
