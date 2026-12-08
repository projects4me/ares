"""
The ports Clio's proactive mode learns of edits through (Clio D-008; Hermes D-035, D-036): a watch that pings
when people change a doc in a proactive AI mode, and an observe session that reads such a doc's feed without a
Docassist request. The gateways are adapters.collab_watch and adapters.collab_observe; the trigger depends only
on these structural types, so its tests use fakes.
"""

from typing import AsyncIterator, Optional, Protocol

from app.schemas.clio_observe import ActivityPing, ObserveEvent


class ActivitySource(Protocol):
    """The watch connection as the ares service; it reconnects on its own and never ends by itself."""

    def pings(self) -> AsyncIterator[ActivityPing]:
        """Activity pings as they come, across reconnects, until the consumer stops iterating (or is cancelled)."""


class ObserveFeed(Protocol):
    """One read-only observe session on one doc, as the agent."""

    @property
    def doc_id(self) -> str: ...

    @property
    def closed(self) -> bool: ...

    @property
    def end_reason(self) -> Optional[str]:
        """Why it ended once closed: idle, stopped, the server's `stopped` reason (ai_mode, unloaded, …), or
        closed when the socket went without one."""

    def events(self) -> AsyncIterator[ObserveEvent]:
        """The snapshot, then a batch per `changes` frame with people's edits (a resync gives a snapshot again);
        the iteration ends when the session closes, after CLIO_OBSERVE_IDLE_SECONDS without people's edits too."""

    async def stop(self) -> None:
        """Ends the session (`stop` done) and waits for the close; nothing when already closed."""


class ObserveConnector(Protocol):
    async def observe(self, doc_id: str, agent_id: str) -> ObserveFeed:
        """Opens an observe session with the agent's delegated token; raises the typed refusal of
        schemas.collab_errors (AiModeRefused, NoWriter, TooManySessions, Forbidden, …)."""
