"""
Builds the Clio request runner from env, or None when Clio is off.

Clio is off (logged; POST /clio/requests answers 503 and Gaia marks the request failed)
when there is no pipeline to run requests with (a given one, else the collab session pipeline,
which needs COLLAB_URL), or GAIA_URL, GAIA_CLIENT_ID or GAIA_CLIENT_SECRET is not set. The
handlers of the request kinds are plugged into the pipeline (ask, review and proactive);
a request of a kind without one fails with not_supported.

Env:
- CLIO_QUEUE_SIZE: accepted requests that may wait to run (default 100)
- CLIO_CONCURRENCY: requests run at once (default 2)
- COLLAB_URL: the collab server; Clio is off without it (the run settings are in services.clio_settings)
"""

import asyncio
import functools
import logging
import os
from typing import Mapping, Optional

from app.adapters.collab_intents import CollabIntentsClient
from app.adapters.gaia_docassist import GaiaDocassistClient
from app.adapters.mnemosyne_client import MnemosyneClient
from app.factories.ai_service_factory import AIServiceFactory
from app.schemas.clio_proactive import KIND_PROACTIVE
from app.services.clio_ask_handler import ClioAskHandler
from app.services.clio_conflict_notes import ClioConflictNotes
from app.services.clio_evidence_counter import CountingEvidenceSink
from app.services.clio_gate import ClioGate
from app.services.clio_grounding import ClioGrounding, GroundingLimits
from app.services.clio_ports import ClioHandler, ClioPipeline
from app.services.clio_outcomes import ClioOutcomes
from app.services.clio_proactive_handler import ClioProactiveHandler
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_writer import ProactiveWriter
from app.services.clio_review_handler import ClioReviewHandler
from app.services.clio_run_service import report_dropped, run_request
from app.services.clio_runner import ClioRunner
from app.services.clio_session_pipeline import CollabClioPipeline
from app.services.clio_settings import settings_from_env

logger = logging.getLogger(__name__)

REQUIRED_ENV = ("GAIA_URL", "GAIA_CLIENT_ID", "GAIA_CLIENT_SECRET")
DEFAULT_QUEUE_SIZE = 100
DEFAULT_CONCURRENCY = 2


class ClioFactory:
    """Wires the pipeline, the Docassist gateway and the queue into one ClioRunner."""

    @classmethod
    def create_clio_runner(cls, pipeline: Optional[ClioPipeline] = None,
                           handlers: Optional[Mapping[str, ClioHandler]] = None,
                           ledger: Optional[ProactiveLedger] = None) -> Optional[ClioRunner]:
        """ledger: the proactive ledger the proactive trigger shares with the proactive handler (a new one when
        not given)."""
        missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
        if missing:
            logger.warning("Clio is off: %s not set", ", ".join(missing))
            return None
        if pipeline is None and not os.getenv("COLLAB_URL"):
            logger.warning("Clio is off: COLLAB_URL not set")
            return None
        docassist = GaiaDocassistClient.from_env()
        close = docassist.aclose
        if pipeline is None:
            collab = CollabIntentsClient.from_env(docassist.agent_token)
            closers = [collab.aclose, docassist.aclose]
            if handlers is None:
                mnemosyne = MnemosyneClient.from_env(docassist.agent_token)
                closers.append(mnemosyne.aclose)
                handlers = _default_handlers(docassist, mnemosyne, ledger or ProactiveLedger())
            pipeline = CollabClioPipeline(collab, handlers, settings_from_env(), AIServiceFactory.default_provider())
            close = functools.partial(_close_all, *closers)
        return ClioRunner(functools.partial(run_request, pipeline, docassist),
                          max_size=_positive_int_env("CLIO_QUEUE_SIZE", DEFAULT_QUEUE_SIZE),
                          concurrency=_positive_int_env("CLIO_CONCURRENCY", DEFAULT_CONCURRENCY),
                          on_dropped=functools.partial(report_dropped, docassist),
                          close=close)


def _default_handlers(docassist: GaiaDocassistClient, mnemosyne: MnemosyneClient,
                      ledger: ProactiveLedger) -> Mapping[str, ClioHandler]:
    try:
        adapter = AIServiceFactory.create_ai_service()
    except Exception as e:
        logger.warning("Clio ask, review and proactive are off: no AI adapter (%s)", type(e).__name__)
        return {}
    grounding = ClioGrounding(mnemosyne, adapter, CountingEvidenceSink(), GroundingLimits.from_env())
    proactive = ClioProactiveHandler(ClioGate(adapter), ProactiveWriter(adapter, grounding), ledger, docassist,
                                     conflicts=ClioConflictNotes(mnemosyne), knowledge=mnemosyne,
                                     outcomes=ClioOutcomes(mnemosyne))
    return {"ask": ClioAskHandler(adapter, docassist, grounding=grounding),
            "review": ClioReviewHandler(adapter, docassist, grounding=grounding),
            KIND_PROACTIVE: proactive}


async def _close_all(*closers) -> None:
    results = await asyncio.gather(*(closer() for closer in closers), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name) or default)
    except ValueError:
        logger.warning("%s is not a whole number; using %s", name, default)
        return default
    return value if value > 0 else default
