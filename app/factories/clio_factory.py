"""
Builds the Clio request runner from env, or None when Clio is off.

Clio is off (logged; POST /clio/requests answers 503 and Gaia marks the request failed)
when there is no pipeline to run requests with, or GAIA_URL, GAIA_CLIENT_ID or
GAIA_CLIENT_SECRET is not set. The gate and writer pipeline (Clio D-004) is built in its
own issue; until then Clio stays off rather than accept requests it can't answer.

Env:
- CLIO_QUEUE_SIZE: accepted requests that may wait to run (default 100)
- CLIO_CONCURRENCY: requests run at once (default 2)
"""

import functools
import logging
import os
from typing import Optional

from app.adapters.gaia_docassist import GaiaDocassistClient
from app.services.clio_ports import ClioPipeline
from app.services.clio_run_service import report_dropped, run_request
from app.services.clio_runner import ClioRunner

logger = logging.getLogger(__name__)

REQUIRED_ENV = ("GAIA_URL", "GAIA_CLIENT_ID", "GAIA_CLIENT_SECRET")
DEFAULT_QUEUE_SIZE = 100
DEFAULT_CONCURRENCY = 2


class ClioFactory:
    """Wires the pipeline, the Docassist gateway and the queue into one ClioRunner."""

    @classmethod
    def create_clio_runner(cls, pipeline: Optional[ClioPipeline] = None) -> Optional[ClioRunner]:
        if pipeline is None:
            logger.warning("Clio is off: there is no Clio pipeline")
            return None
        missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
        if missing:
            logger.warning("Clio is off: %s not set", ", ".join(missing))
            return None
        docassist = GaiaDocassistClient.from_env()
        return ClioRunner(functools.partial(run_request, pipeline, docassist),
                          max_size=_positive_int_env("CLIO_QUEUE_SIZE", DEFAULT_QUEUE_SIZE),
                          concurrency=_positive_int_env("CLIO_CONCURRENCY", DEFAULT_CONCURRENCY),
                          on_dropped=functools.partial(report_dropped, docassist),
                          close=docassist.aclose)


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name) or default)
    except ValueError:
        logger.warning("%s is not a whole number; using %s", name, default)
        return default
    return value if value > 0 else default
