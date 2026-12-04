"""
The port a Clio run writes to a doc through: a session on the collab server's agent intent API
(hermes collab/docs/agent-intents-contract.md Part 1; Clio D-003, Hermes D-027). The gateway is
adapters.collab_intents; the services depend only on these structural types.

- CollabConnector.open(): `hello` as the agent, for the Docassist request; returns the ready session.
- CollabSession: the doc view the feed keeps, one method per message, and the server's events.

Every request answers its `ok` or raises the typed error of schemas.collab_errors (SessionClosed once
the socket is closed). A write takes the read set the agent based it on (DocView.read_set when it read).
"""

from typing import List, Optional, Protocol, Sequence

from app.schemas.collab_doc_view import DocView
from app.schemas.collab_intents import (
    Change, LeaseGranted, Proposed, Quote, ReadEntry, Ready, SessionEvent, StreamStarted, StreamUpdated,
)


class CollabSession(Protocol):
    """One agent session on one doc, acting for the person who made the request."""

    @property
    def ready(self) -> Ready:
        """What the server granted at `hello`."""

    @property
    def view(self) -> DocView:
        """The doc as the change feed shows it now."""

    @property
    def closed(self) -> bool:
        """True once the socket is closed."""

    async def wait_for_update(self, after_seq: Optional[int] = None, timeout: Optional[float] = None) -> int:
        """Waits until the view's seq passes after_seq (default: its seq now) and returns it; for retrying after
        `stale`. Raises SessionClosed when the session closes, asyncio.TimeoutError after timeout seconds."""

    async def next_event(self, timeout: Optional[float] = None) -> SessionEvent:
        """The next server event (SuggestionDecided, LeaseEnded, Stopped, Closed); Closed comes last and
        again on every later call. asyncio.TimeoutError after timeout seconds."""

    async def propose(self, read_set: Sequence[ReadEntry], changes: Sequence[Change],
                      reason: Optional[str] = None) -> Proposed: ...

    async def stream_start(self, stream_id: str, read_set: Sequence[ReadEntry], after: Optional[str],
                           reason: Optional[str] = None) -> StreamStarted: ...

    async def stream_update(self, stream_id: str, content: List[dict]) -> StreamUpdated:
        """Replaces the stream's content, paced to maxStreamUpdatesPerSecond: an update overtaken while it
        waits for its turn is not sent and answers coalesced."""

    async def stream_end(self, stream_id: str, content: Optional[List[dict]] = None) -> bool:
        """Ends the stream; True when the server removed it (no content)."""

    async def stream_cancel(self, stream_id: str) -> None: ...

    async def note(self, read_set: Sequence[ReadEntry], block_id: str, text: str, quote: Optional[Quote] = None,
                   severity: str = "info") -> str:
        """Adds a review note; returns its id."""

    async def lease(self, read_set: Sequence[ReadEntry], block_ids: Sequence[str]) -> LeaseGranted: ...

    async def lease_release(self, lease_id: str) -> None: ...

    async def stop(self, reason: str) -> None:
        """Ends the agent's work (done, cancelled or failed) and waits for the server to close the session."""

    async def aclose(self) -> None:
        """Closes the socket without `stop` (the server treats it as `disconnected`)."""


class CollabConnector(Protocol):
    """Opens agent sessions on the collab server."""

    async def open(self, doc_id: str, request_id: str, agent_id: str) -> CollabSession:
        """Says `hello` as the agent for the Docassist request; raises the typed refusal (with its close code)."""
