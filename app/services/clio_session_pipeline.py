"""
The Clio pipeline: runs one Docassist request in a collab session and reports how it ended.

It owns what Ask and Review share; the kinds plug in as handlers (ClioHandler), built in their own issues.
A kind without a handler fails with not_supported.

Per request: take the settings from the agent's `modelConfig` in the request over the env ones (Clio D-007),
open a session as the request's agent (the connector waits for the snapshot), run the handler for the kind,
then stop the session. A request naming a provider other than the one the handlers' adapter is for fails with
provider_not_supported before any session or model call: no silent fallback to another provider. A run ends as
- done;
- failed with a short reason: doc_busy, no_writer, doc_locked, access_lost, protocol, model_error, model_not_found
  (the provider refused the model), provider_not_supported
  (clio_endings maps each error code and `stopped` reason of the contract §1.9);
- stopped: the runner cancelled the task, or the server sent `stopped` (request_closed, cancelled).
Every ending reports what the model calls spent. Tokens, prompts and doc content are never logged.
"""

import asyncio
import logging
from typing import Mapping, Optional

from app.schemas import collab_errors as errors
from app.schemas.clio import ClioOutcome, ClioRequest, DocassistStatus
from app.schemas.collab_intents import Closed, Stopped
from app.services import clio_endings as endings
from app.services.clio_ports import ClioHandler, ClioPipeline, ClioPipelineError
from app.services.clio_settings import ClioSettings, settings_for_agent
from app.services.clio_usage import ClioModelError, UsageMeter
from app.services.clio_work import ClioWork
from app.services.collab_ports import CollabConnector, CollabSession

logger = logging.getLogger(__name__)

SNAPSHOT_WAIT_SECONDS = 10.0
STOP_WAIT_SECONDS = 5.0
INTERNAL = "internal"


class CollabClioPipeline(ClioPipeline):
    def __init__(self, connector: CollabConnector, handlers: Mapping[str, ClioHandler], settings: ClioSettings,
                 provider: Optional[str] = None):
        """provider: the one the handlers' adapter is for; None accepts any (the handlers are provider-neutral)."""
        self._connector = connector
        self._handlers = handlers
        self._settings = settings
        self._provider = provider.lower() if provider else None

    async def run(self, request: ClioRequest) -> ClioOutcome:
        handler = self._handlers.get(request.kind)
        if handler is None:
            return ClioOutcome(DocassistStatus.FAILED, reason=endings.NOT_SUPPORTED)
        if not self._supports(request.provider):
            logger.warning("Clio request %s: provider %r is not supported", request.requestId, request.provider)
            return ClioOutcome(DocassistStatus.FAILED, reason=endings.PROVIDER_NOT_SUPPORTED)
        settings = settings_for_agent(request.modelConfig, self._settings)
        meter = UsageMeter(settings)
        session: Optional[CollabSession] = None
        status, reason, server_ended = DocassistStatus.FAILED, endings.PROTOCOL, False
        try:
            session = await self._connector.open(request.docId, request.requestId, request.agentId)
            if session.view.seq is None:
                await session.wait_for_update(timeout=SNAPSHOT_WAIT_SECONDS)
            status, reason, server_ended = await self._work(handler, ClioWork(request, session, meter, settings))
        except asyncio.CancelledError:
            status, reason = DocassistStatus.STOPPED, "cancelled"
        except errors.SessionClosed as e:
            (status, reason), server_ended = endings.closed_ending(e), True
        except errors.CollabError as e:
            status, reason = DocassistStatus.FAILED, endings.error_reason(e)
        except asyncio.TimeoutError:
            status, reason = DocassistStatus.FAILED, endings.PROTOCOL
        except Exception as e:
            # Keep the usage the model calls already cost; only the type is logged.
            logger.error("Clio request %s failed: %s", request.requestId, type(e).__name__)
            status, reason = DocassistStatus.FAILED, INTERNAL
        finally:
            await self._finish(session, status, reason, server_ended)
        return ClioOutcome(status, meter.usage(), reason if status != DocassistStatus.DONE else None)

    def _supports(self, provider: Optional[str]) -> bool:
        """No provider in the request means the default one."""
        return not provider or self._provider is None or provider.lower() == self._provider

    async def _work(self, handler: ClioHandler, work: ClioWork):
        """Runs the handler beside the session's events. Returns (status, reason, whether the server ended it)."""
        handling = asyncio.create_task(handler.handle(work))
        watching = asyncio.create_task(self._watch(work))
        try:
            await asyncio.wait({handling, watching}, return_when=asyncio.FIRST_COMPLETED)
            if watching.done():
                # The server ending the session wins over a handler finishing in the same turn.
                try:
                    status, reason = watching.result()
                except errors.SessionClosed as e:
                    return (*endings.closed_ending(e), True)
                except errors.CollabError as e:
                    return DocassistStatus.FAILED, endings.error_reason(e), False
                except Exception as e:
                    logger.error("Clio request %s: session events failed: %s", work.request.requestId,
                                 type(e).__name__)
                    return DocassistStatus.FAILED, INTERNAL, False
                return status, reason, True
            try:
                handling.result()
            except errors.SessionClosed as e:
                return (*endings.closed_ending(e), True)
            except errors.CollabError as e:
                return DocassistStatus.FAILED, endings.error_reason(e), False
            except ClioPipelineError as e:
                return DocassistStatus.FAILED, str(e), False
            except ClioModelError as e:
                logger.error("Clio request %s: model call failed: %s (model %s)", work.request.requestId,
                             e.error_type, e.model or "adapter default")
                return DocassistStatus.FAILED, (endings.MODEL_NOT_FOUND if e.not_found else endings.MODEL_ERROR), False
            except Exception as e:
                # Only the type: the message or traceback could hold the prompt or the doc.
                logger.error("Clio request %s failed: %s", work.request.requestId, type(e).__name__)
                return DocassistStatus.FAILED, INTERNAL, False
            return DocassistStatus.DONE, "done", False
        finally:
            for task in (handling, watching):
                task.cancel()
            await asyncio.gather(handling, watching, return_exceptions=True)

    async def _watch(self, work: ClioWork):
        """Passes the session's events on to the handler until the server ends the session: (status, reason)."""
        while True:
            event = await work.session.next_event()
            if isinstance(event, Stopped):
                return endings.stopped_ending(event.reason)
            if isinstance(event, Closed):
                return DocassistStatus.FAILED, endings.error_reason(event.cause)
            work.events.put_nowait(event)

    async def _finish(self, session: Optional[CollabSession], status: DocassistStatus, reason: str,
                      server_ended: bool) -> None:
        """Stops the session the way the run ended (the server already closed one it ended); never raises
        but for the cancellation of the caller."""
        if session is None:
            return
        try:
            if server_ended or session.closed:
                await session.aclose()
            else:
                stop_reason = {DocassistStatus.DONE: "done", DocassistStatus.STOPPED: "cancelled"}.get(status, "failed")
                await asyncio.wait_for(asyncio.shield(session.stop(stop_reason)), STOP_WAIT_SECONDS)
        except Exception as e:
            logger.warning("Clio session did not stop cleanly (%s)", type(e).__name__)
            try:
                await session.aclose()
            except Exception:
                pass
