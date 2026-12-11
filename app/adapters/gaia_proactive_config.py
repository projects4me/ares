"""
Gaia gateway for the config of a proactive run, read as the ares service client (a proactive run has no Gaia
request that brings it):

- the project's Projectai: GET /api/v1/projectai?query=((Projectai.projectId : <id>)): `enabled`, `agentId`, `provider`
- the acting agent's `modelConfig`: GET /api/v1/agent/<id>
- the doc's `aiOpenPerPerson`, `aiExpiryMinutes` and `aiDailyBudgetUsd`: GET /api/v1/doc/<id>

Gaia hiding a record (403/404) reads as AI off. Other failures raise the errors in gaia_errors, so the caller
does not run (scopes projectai.get, agent.get, doc.get on the ares client).
"""

import re
from typing import Any, Dict, Optional
from urllib.parse import quote

import httpx

from app.adapters import gaia_transport as transport
from app.adapters.gaia_auth import GaiaAuth
from app.adapters.gaia_errors import GaiaUnavailable, InvalidRecordId
from app.schemas.clio_proactive import GaiaProactiveConfig

_RECORD_ID = re.compile(r"[0-9A-Za-z-]{1,64}")


class GaiaProactiveConfigClient:
    """Owns the service reads that make up a proactive run's config."""

    def __init__(self, http: httpx.AsyncClient, auth: GaiaAuth):
        self._http = http
        self._auth = auth

    @classmethod
    def from_env(cls) -> "GaiaProactiveConfigClient":
        """A client on its own connection pool, signed in as the ares service client from env. Close it with aclose()."""
        http = httpx.AsyncClient(timeout=transport.timeout_from_env())
        return cls(http, GaiaAuth.from_env(http))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def read(self, doc_id: str, project_id: str) -> Optional[GaiaProactiveConfig]:
        """The config, or None when Gaia hides the project's AI, the agent or the doc (AI is off)."""
        for value in (doc_id, project_id):
            if not value or not _RECORD_ID.fullmatch(value):
                raise InvalidRecordId("A doc and a project id must be Gaia record ids")
        projectai = await self._projectai(project_id)
        if projectai is None:
            return None
        agent_id = projectai.get("agentId") if isinstance(projectai.get("agentId"), str) else None
        enabled = projectai.get("enabled") is True
        provider = projectai.get("provider") if isinstance(projectai.get("provider"), str) else None
        if not enabled or not agent_id or not _RECORD_ID.fullmatch(agent_id):
            return GaiaProactiveConfig(False, None, provider, None, None, None, None)
        agent = await self._attributes(f"agent/{quote(agent_id, safe='')}", "agent")
        doc = await self._attributes(f"doc/{quote(doc_id, safe='')}", "doc")
        if agent is None or doc is None:
            return None
        model_config = agent.get("modelConfig")
        return GaiaProactiveConfig(
            enabled=True, agent_id=agent_id, provider=provider,
            model_config=model_config if isinstance(model_config, dict) else None,
            open_per_person=_whole(doc.get("aiOpenPerPerson")),
            expiry_minutes=_whole(doc.get("aiExpiryMinutes")),
            daily_budget_usd=_amount(doc.get("aiDailyBudgetUsd")))

    async def _projectai(self, project_id: str) -> Optional[Dict[str, Any]]:
        params = {"query": f"((Projectai.projectId : {project_id}))", "limit": "1"}
        response = await transport.send(self._http, self._auth, "GET", "projectai", params=params)
        if response.status_code in (403, 404):
            return None
        transport.raise_for_status(response, "GET", "projectai")
        try:
            payload = response.json()
        except ValueError:
            payload = None
        data = payload.get("data", []) if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise GaiaUnavailable(f"Gaia answered {response.status_code} without a projectai list",
                                  response.status_code)
        if not data:
            return None
        first = data[0].get("attributes") if isinstance(data[0], dict) else None
        return first if isinstance(first, dict) else {}

    async def _attributes(self, path: str, resource: str) -> Optional[Dict[str, Any]]:
        response = await transport.send(self._http, self._auth, "GET", path)
        if response.status_code in (403, 404):
            return None
        transport.raise_for_status(response, "GET", resource)
        return transport.attributes(response)


def _whole(value: Any) -> Optional[int]:
    """A positive whole number, else None (the default applies)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value if isinstance(value, int) and value > 0 else None


def _amount(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value >= 0 else None
