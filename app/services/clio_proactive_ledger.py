"""
Clio's in-memory proactive ledger (per doc): who has open suggestions, when they expire, the daily budget pause and
the section titles people rejected.

Ares has no storage: after a restart sessions drop and their suggestions expire anyway, so memory is enough. Limits
come in as values (the caller supplies the doc's settings); nothing here calls Gaia. State is guarded by a lock and
bounded: a doc with nothing open and no active pause, not touched for IDLE_FORGET, is forgotten on the next call.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from threading import Lock
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

IDLE_FORGET = timedelta(days=1)
MAX_REJECTED_TITLES = 200


@dataclass
class _Open:
    person: str
    deadline: datetime
    title: str = ""
    block_id: Optional[str] = None


@dataclass
class _DocState:
    touched: datetime
    open: Dict[str, _Open] = field(default_factory=dict)
    paused_until: Optional[datetime] = None
    # normalised title -> (title, the block it targeted); insertion order: oldest first
    rejected_titles: Dict[str, Tuple[str, Optional[str]]] = field(default_factory=dict)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _next_utc_midnight(now: datetime) -> datetime:
    return datetime.combine(now.date() + timedelta(days=1), time.min, tzinfo=timezone.utc)


class ProactiveLedger:
    """Open proactive suggestions, expiry, budget pause and rejected titles, per doc."""

    def __init__(self, clock: Callable[[], datetime] = _utc_now):
        self._clock = clock
        self._docs: Dict[str, _DocState] = {}
        self._lock = Lock()

    def has_room(self, doc_id: str, person: str, limit: int) -> bool:
        """True while the person has fewer than `limit` open suggestions on the doc."""
        with self._lock:
            state = self._state(doc_id, create=False)
            return self._count(state, person) < limit

    def try_add(self, doc_id: str, person: str, suggestion_id: str, expiry_minutes: int,
                limit: int, title: str = "", block_id: Optional[str] = None) -> Optional[datetime]:
        """Checks the person's limit and records the suggestion (with its section title and target block, for
        open_sections) in one step; None when there is no room."""
        with self._lock:
            state = self._state(doc_id, create=False)
            if state is not None and suggestion_id in state.open:
                return state.open[suggestion_id].deadline
            if self._count(state, person) >= limit:
                return None
            return self._add(doc_id, person, suggestion_id, expiry_minutes, title, block_id)

    def add(self, doc_id: str, person: str, suggestion_id: str, expiry_minutes: int, title: str = "",
            block_id: Optional[str] = None) -> datetime:
        """Records an open suggestion; returns its expiry deadline (created + expiry_minutes).

        Idempotent: an id already open keeps its first person and deadline."""
        with self._lock:
            return self._add(doc_id, person, suggestion_id, expiry_minutes, title, block_id)

    def decide(self, doc_id: str, suggestion_id: str) -> bool:
        """A suggestion was accepted, rejected or expired: frees its slot. False if it was not open."""
        with self._lock:
            state = self._state(doc_id, create=False)
            if state is None or state.open.pop(suggestion_id, None) is None:
                return False
            state.touched = self._clock()
            return True

    def due(self) -> List[Tuple[str, str]]:
        """(doc id, suggestion id) of every open suggestion whose deadline has passed, oldest first."""
        with self._lock:
            now = self._clock()
            found = [(item.deadline, doc_id, suggestion_id) for doc_id, state in self._docs.items()
                     for suggestion_id, item in state.open.items() if item.deadline <= now]
            return [(doc_id, suggestion_id) for _, doc_id, suggestion_id in sorted(found)]

    def pause(self, doc_id: str) -> bool:
        """Pauses the doc until the next UTC midnight (a doc_budget refusal). True, and logged, only the first time."""
        with self._lock:
            state = self._state(doc_id)
            now = self._clock()
            if state.paused_until is not None and state.paused_until > now:
                return False
            state.paused_until = _next_utc_midnight(now)
            logger.warning("Clio proactive paused for doc %s until %s (doc_budget)", doc_id,
                           state.paused_until.isoformat())
            return True

    def is_paused(self, doc_id: str) -> bool:
        with self._lock:
            state = self._state(doc_id, create=False)
            return state is not None and state.paused_until is not None and state.paused_until > self._clock()

    def open_sections(self, doc_id: str) -> List[Tuple[str, Optional[str]]]:
        """(title, target block) of the doc's open suggestions that have a title, oldest deadline first."""
        with self._lock:
            state = self._state(doc_id, create=False)
            items = sorted(state.open.values(), key=lambda item: item.deadline) if state else []
            return [(item.title, item.block_id) for item in items if item.title]

    def reject_title(self, doc_id: str, title: str, block_id: Optional[str] = None) -> None:
        key = self._normalise(title)
        if not key:
            return
        with self._lock:
            state = self._state(doc_id)
            state.rejected_titles.pop(key, None)
            state.rejected_titles[key] = (title, block_id)
            while len(state.rejected_titles) > MAX_REJECTED_TITLES:
                del state.rejected_titles[next(iter(state.rejected_titles))]

    def rejected_sections(self, doc_id: str) -> List[Tuple[str, Optional[str]]]:
        """(title, target block) of the sections people rejected in the doc, oldest first."""
        with self._lock:
            state = self._state(doc_id, create=False)
            return list(state.rejected_titles.values()) if state else []

    def is_rejected_title(self, doc_id: str, title: str) -> bool:
        with self._lock:
            state = self._state(doc_id, create=False)
            return state is not None and self._normalise(title) in state.rejected_titles

    @staticmethod
    def _normalise(title: str) -> str:
        return " ".join(title.split()).casefold()

    @staticmethod
    def _count(state: Optional[_DocState], person: str) -> int:
        return 0 if state is None else sum(1 for item in state.open.values() if item.person == person)

    def _add(self, doc_id: str, person: str, suggestion_id: str, expiry_minutes: int, title: str = "",
             block_id: Optional[str] = None) -> datetime:
        state = self._state(doc_id)
        existing = state.open.get(suggestion_id)
        if existing is not None:
            return existing.deadline
        deadline = self._clock() + timedelta(minutes=expiry_minutes)
        state.open[suggestion_id] = _Open(person, deadline, title, block_id)
        return deadline

    @staticmethod
    def _forgettable(state: _DocState, now: datetime) -> bool:
        paused = state.paused_until is not None and state.paused_until > now
        return not state.open and not paused and now - state.touched >= IDLE_FORGET

    def _state(self, doc_id: str, create: bool = True):
        """The doc's state (touched now when created or fetched for writing); forgets idle docs first."""
        now = self._clock()
        for stale in [key for key, value in self._docs.items() if self._forgettable(value, now)]:
            del self._docs[stale]
        state = self._docs.get(doc_id)
        if state is None and create:
            state = self._docs[doc_id] = _DocState(now)
        elif state is not None and create:
            state.touched = now
        return state
