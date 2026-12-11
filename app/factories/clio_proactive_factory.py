"""
Builds Clio's proactive trigger from env, or None when proactive mode is off.

It is off (logged) without the Clio runner (Clio off: no Gaia settings or no collab) or without COLLAB_URL. The
trigger gets its own Gaia and collab gateways (the service sign-in for the watch, the doc settings and the config,
the agents' delegated tokens for observe sessions, the proactive rows and Mnemosyne's validate) and shares the
runner and the proactive ledger with the Clio pipeline.

Env: COLLAB_URL, GAIA_URL, GAIA_CLIENT_ID, GAIA_CLIENT_SECRET, MNEMOSYNE_URL; the first pass, settle, tick,
observe and config settings are read by the modules that use them.
"""

import asyncio
import functools
import logging
import os
from typing import Optional

import httpx

from app.adapters import gaia_transport as transport
from app.adapters.collab_intents import CollabIntentsClient
from app.adapters.collab_observe import CollabObserveClient
from app.adapters.collab_watch import CollabWatch
from app.adapters.gaia_auth import GaiaAuth
from app.adapters.gaia_doc_ai import GaiaDocAIClient
from app.adapters.gaia_docassist import GaiaDocassistClient
from app.adapters.gaia_proactive_config import GaiaProactiveConfigClient
from app.adapters.mnemosyne_client import MnemosyneClient
from app.services.clio_proactive_config import ProactiveConfigService
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_rules import ProactiveRules, RuleLimits
from app.services.clio_proactive_starter import ProactiveStarter
from app.services.clio_proactive_trigger import ClioProactiveTrigger, tick_seconds_from_env
from app.services.clio_runner import ClioRunner
from app.services.clio_settle import ChangeSettler, settle_seconds_from_env

logger = logging.getLogger(__name__)


class ClioProactiveFactory:
    """Wires the watch, observe, config, first pass, ledger and starter into one ClioProactiveTrigger."""

    @classmethod
    def create_trigger(cls, runner: Optional[ClioRunner], ledger: ProactiveLedger) -> Optional[ClioProactiveTrigger]:
        if runner is None:
            logger.warning("Clio proactive mode is off: Clio is off")
            return None
        if not os.getenv("COLLAB_URL"):
            logger.warning("Clio proactive mode is off: COLLAB_URL not set")
            return None
        try:
            return cls._build(runner, ledger)
        except Exception as e:  # a bad setting turns proactive mode off; it never stops the app from starting
            logger.error("Clio proactive mode is off: %s", type(e).__name__)
            return None

    @staticmethod
    def _build(runner: ClioRunner, ledger: ProactiveLedger) -> ClioProactiveTrigger:
        service_http = httpx.AsyncClient(timeout=transport.timeout_from_env())
        service_auth = GaiaAuth.from_env(service_http)
        watch = CollabWatch.from_env(service_auth)
        docassist = GaiaDocassistClient.from_env()
        doc_ai = GaiaDocAIClient.from_env()
        config_source = GaiaProactiveConfigClient.from_env()
        intents = CollabIntentsClient.from_env(docassist.agent_token)
        mnemosyne = MnemosyneClient.from_env(docassist.agent_token)
        settle_seconds = settle_seconds_from_env()
        starter = ProactiveStarter(doc_ai, docassist, docassist, runner.submit)
        close = functools.partial(_close_all, watch.aclose, intents.aclose, mnemosyne.aclose, config_source.aclose,
                                  doc_ai.aclose, docassist.aclose, service_http.aclose)
        return ClioProactiveTrigger(watch, CollabObserveClient.from_env(intents),
                                    ProactiveConfigService.from_env(config_source), ledger,
                                    ProactiveRules(mnemosyne, RuleLimits.from_env()), ChangeSettler(settle_seconds),
                                    starter, runner.is_active, tick_seconds_from_env(settle_seconds), close=close)


async def _close_all(*closers) -> None:
    results = await asyncio.gather(*(closer() for closer in closers), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            logger.error("Could not close a Clio proactive gateway: %s", type(result).__name__)
