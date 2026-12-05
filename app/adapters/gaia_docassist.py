"""
Gaia gateway for Docassist (Gaia Docs D-008): writes a Clio run's status and usage to
its Docassist row, as the agent the request names.

- report(request_id, agent_id, report): PATCH /api/v1/docassist/<request_id> with
  {status, reason?, inputTokens, outputTokens, costUsd, dateFinished}, using the
  agent's token from the agent-delegation grant (Gaia RBAC D-067), limited to
  DELEGATION_SCOPE. Gaia accepts it from the row's agent only and only moving forward.

- doc_title(doc_id, agent_id): GET doc/<id> as the agent, for the Ask prompt's context.

- agent_token(agent_id): the same agent's token, for the collab server's intent `hello`
  (adapters.collab_intents), so Clio signs in once per agent.

A missing row (404) and a status Gaia won't move to (409) come back as ReportRefused;
other failures raise the errors in gaia_errors. A 401 gets a fresh agent token and retries
once. The agent's sign-in is kept per agent, so its token is reused until it expires.
"""

from typing import Dict, Union
from urllib.parse import quote

import httpx

from app.adapters import gaia_transport as transport
from app.adapters.gaia_auth import GaiaAuth
from app.schemas.clio import DocassistReport, ReportRefused, ReportStored

RESOURCE = "docassist"
# What Clio needs as the agent: read the doc and the request, and update the request. user.get is for
# collab's agent hello, which reads /user/me with this token to learn the agent user's id; without it
# Gaia answers 403 and collab refuses the hello.
DELEGATION_SCOPE = "doc.get docassist.get docassist.update user.get"


class GaiaDocassistClient:
    """Owns the PATCH of a Docassist row and the agent sign-ins it goes out with."""

    def __init__(self, http: httpx.AsyncClient, auth: GaiaAuth):
        self._http = http
        self._auth = auth
        self._agents: Dict[str, GaiaAuth] = {}

    @classmethod
    def from_env(cls) -> "GaiaDocassistClient":
        """A client on its own connection pool, signing in with GAIA_URL, GAIA_CLIENT_ID and GAIA_CLIENT_SECRET
        (GAIA_TIMEOUT_SECONDS). Close it with aclose()."""
        http = httpx.AsyncClient(timeout=transport.timeout_from_env())
        return cls(http, GaiaAuth.from_env(http))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def report(self, request_id: str, agent_id: str,
                     report: DocassistReport) -> Union[ReportStored, ReportRefused]:
        if not request_id:
            raise ValueError("A request id is required")
        body = {"data": {"type": RESOURCE, "id": request_id, "attributes": _attributes(report)}}
        path = f"{RESOURCE}/{quote(request_id, safe='')}"
        response = await transport.send(self._http, self._agent_auth(agent_id), "PATCH", path, json=body)
        if response.status_code in (404, 409):
            return ReportRefused(request_id, response.status_code)
        transport.raise_for_status(response, "PATCH", RESOURCE)
        return ReportStored(request_id)

    async def doc_title(self, doc_id: str, agent_id: str) -> str:
        """The doc's title as the agent (GET doc/<id>); empty when Gaia refuses or has no such doc."""
        if not doc_id:
            raise ValueError("A doc id is required")
        response = await transport.send(self._http, self._agent_auth(agent_id), "GET",
                                        f"doc/{quote(doc_id, safe='')}")
        if response.status_code in (401, 403, 404):
            return ""
        transport.raise_for_status(response, "GET", "doc")
        title = transport.attributes(response).get("title")
        return title if isinstance(title, str) else ""

    async def agent_token(self, agent_id: str) -> str:
        """The agent's delegated token (DELEGATION_SCOPE), cached per agent until it expires."""
        return await self._agent_auth(agent_id).token()

    def _agent_auth(self, agent_id: str) -> GaiaAuth:
        auth = self._agents.get(agent_id)
        if auth is None:
            auth = self._auth.for_agent(agent_id, DELEGATION_SCOPE)
            self._agents[agent_id] = auth
        return auth


def _attributes(report: DocassistReport) -> dict:
    attributes = {"status": report.status.value}
    if report.reason:
        attributes["reason"] = report.reason
    if report.usage is not None:
        attributes["inputTokens"] = report.usage.input_tokens
        attributes["outputTokens"] = report.usage.output_tokens
        attributes["costUsd"] = report.usage.cost_usd
    if report.date_finished:
        attributes["dateFinished"] = report.date_finished
    return attributes
