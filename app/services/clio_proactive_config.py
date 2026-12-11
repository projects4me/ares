"""
The config of a proactive run on a doc (Clio D-004 limits), read from Gaia because a proactive run has no Gaia
request that brings it, and kept in a short-lived cache.

A doc's null limits fall back to env. The daily budget has no default here: it is Gaia's (`doc_budget`).
AI off in the project or no acting agent means no proactive work (None). When Gaia cannot be read the run does
not happen either; the failure is logged by type only, and is not cached.

Env:
- CLIO_PROACTIVE_CONFIG_TTL_SECONDS: how long a read config is reused (default 30; 0 reads every time)
- CLIO_PROACTIVE_OPEN_PER_PERSON: open proactive suggestions per person per doc (default 3)
- CLIO_PROACTIVE_EXPIRY_MINUTES: how long a proactive suggestion stays open (default 30)
"""

import logging
import os
import time
from typing import Callable, Dict, Optional, Protocol, Tuple

from app.adapters.gaia_errors import GaiaError
from app.schemas.clio_proactive import GaiaProactiveConfig, ProactiveDocConfig

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 30.0
DEFAULT_OPEN_PER_PERSON = 3
DEFAULT_EXPIRY_MINUTES = 30


class ProactiveConfigSource(Protocol):
    """Where the Gaia config comes from (adapters.gaia_proactive_config.GaiaProactiveConfigClient)."""

    async def read(self, doc_id: str, project_id: str) -> Optional[GaiaProactiveConfig]: ...


class ProactiveDocConfigPort(Protocol):
    """What the trigger and the starter ask: the doc's config, or None when Clio must not work on it."""

    async def config_for(self, doc_id: str, project_id: str) -> Optional[ProactiveDocConfig]: ...


class ProactiveConfigService:
    def __init__(self, source: ProactiveConfigSource, ttl_seconds: float = DEFAULT_TTL_SECONDS,
                 default_open_per_person: int = DEFAULT_OPEN_PER_PERSON,
                 default_expiry_minutes: int = DEFAULT_EXPIRY_MINUTES,
                 clock: Callable[[], float] = time.monotonic):
        self._source = source
        self._ttl = ttl_seconds
        self._open = default_open_per_person
        self._expiry = default_expiry_minutes
        self._clock = clock
        self._cache: Dict[Tuple[str, str], Tuple[float, Optional[ProactiveDocConfig]]] = {}

    @classmethod
    def from_env(cls, source: ProactiveConfigSource) -> "ProactiveConfigService":
        return cls(source,
                   _positive("CLIO_PROACTIVE_CONFIG_TTL_SECONDS", DEFAULT_TTL_SECONDS, float, allow_zero=True),
                   _positive("CLIO_PROACTIVE_OPEN_PER_PERSON", DEFAULT_OPEN_PER_PERSON, int),
                   _positive("CLIO_PROACTIVE_EXPIRY_MINUTES", DEFAULT_EXPIRY_MINUTES, int))

    async def config_for(self, doc_id: str, project_id: str) -> Optional[ProactiveDocConfig]:
        key = (doc_id, project_id)
        now = self._clock()
        hit = self._cache.get(key)
        if hit is not None and now - hit[0] < self._ttl:
            return hit[1]
        try:
            raw = await self._source.read(doc_id, project_id)
        except GaiaError as e:
            logger.warning("Clio proactive config unavailable: %s", type(e).__name__)
            return None
        config = self._resolve(raw)
        if self._ttl > 0:
            self._cache = {k: v for k, v in self._cache.items() if now - v[0] < self._ttl}
            self._cache[key] = (now, config)
        return config

    def _resolve(self, raw: Optional[GaiaProactiveConfig]) -> Optional[ProactiveDocConfig]:
        if raw is None or not raw.enabled or not raw.agent_id:
            return None
        return ProactiveDocConfig(
            agent_id=raw.agent_id, provider=raw.provider, model_config=raw.model_config,
            open_per_person=raw.open_per_person or self._open,
            expiry_minutes=raw.expiry_minutes or self._expiry,
            daily_budget_usd=raw.daily_budget_usd)


def _positive(name: str, default, cast, allow_zero: bool = False):
    try:
        raw = os.getenv(name)
        value = cast(raw) if raw else default
    except ValueError:
        return default
    ok = value >= 0 if allow_zero else value > 0
    return value if ok and value < float("inf") else default
