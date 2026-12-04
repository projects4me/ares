"""What the pipeline hands a handler: the request, the open session, the usage meter, the settings and the
session events the pipeline did not consume itself."""

import asyncio
from dataclasses import dataclass, field
from typing import Awaitable, Callable, TypeVar

from app.schemas.clio import ClioRequest
from app.schemas.collab_doc_view import DocView
from app.schemas.collab_intents import SessionEvent
from app.services.clio_settings import ClioSettings
from app.services.clio_usage import UsageMeter
from app.services.clio_write import write_with_retry
from app.services.collab_ports import CollabSession

T = TypeVar("T")


@dataclass
class ClioWork:
    request: ClioRequest
    session: CollabSession
    meter: UsageMeter
    settings: ClioSettings
    # SuggestionDecided and LeaseEnded events; Stopped and Closed end the run and are not queued.
    events: "asyncio.Queue[SessionEvent]" = field(default_factory=asyncio.Queue)

    async def write(self, send: Callable[[DocView], Awaitable[T]]) -> T:
        """Sends a write built from the view, once more from the fresh view when the doc moved (clio_write)."""
        return await write_with_retry(self.session, send, self.settings.retry_wait_seconds)
