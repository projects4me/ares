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

- create_proactive(doc_id, agent_id, requested_by): POST /api/v1/docassist
  {docId, kind: "proactive", requestedBy} as the agent, with a token limited to PROACTIVE_SCOPE
  (docassist.create), before each proactive run (Clio D-002). The row starts running. Any 4xx
  (the doc's mode, the person's opt-out, a 429 budget, the agent's rights) comes back as RowRefused:
  no run. It has its own token so an agent whose delegationScopes lack docassist.create still runs
  asked requests.

A missing row (404) and a status Gaia won't move to (409) come back as ReportRefused;
other failures raise the errors in gaia_errors. A 401 gets a fresh agent token and retries
once. The agent's sign-in is kept per agent, so its token is reused until it expires.
"""

import re
from typing import Dict, Union
from urllib.parse import quote

import httpx

from app.adapters import gaia_transport as transport
from app.adapters.gaia_auth import GaiaAuth
from app.adapters.gaia_errors import GaiaUnavailable
from app.schemas.clio import DocassistReport, ReportRefused, ReportStored
from app.schemas.clio_proactive import KIND_PROACTIVE, RowCreated, RowRefused

RESOURCE = "docassist"
# What Clio needs as the agent: read the doc and the request, and update the request. user.get is for
# collab's agent hello, which reads /user/me with this token to learn the agent user's id; without it
# Gaia answers 403 and collab refuses the hello.
DELEGATION_SCOPE = "doc.get docassist.get docassist.update user.get"
# Only for creating a proactive row (Gaia Docs D-013); the run then reports with DELEGATION_SCOPE.
PROACTIVE_SCOPE = "docassist.create"


class GaiaDocassistClient:
    """Owns the PATCH of a Docassist row and the agent sign-ins it goes out with."""

    def __init__(self, http: httpx.AsyncClient, auth: GaiaAuth):
        self._http = http
        self._auth = auth
        self._agents: Dict[str, GaiaAuth] = {}
        self._creators: Dict[str, GaiaAuth] = {}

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

    async def create_proactive(self, doc_id: str, agent_id: str,
                               requested_by: str) -> Union[RowCreated, RowRefused]:
        """Create the proactive Docassist row for the person whose edit triggered the run."""
        if not doc_id or not requested_by:
            raise ValueError("A doc id and the triggering person are required")
        body = {"data": {"type": RESOURCE, "attributes": {
            "docId": doc_id, "kind": KIND_PROACTIVE, "requestedBy": requested_by}}}
        response = await transport.send(self._http, self._creator_auth(agent_id), "POST", RESOURCE, json=body)
        if 400 <= response.status_code < 500:
            return RowRefused(response.status_code, _reason_code(transport.error_detail(response)))
        transport.raise_for_status(response, "POST", RESOURCE)
        try:
            data = response.json().get("data") or {}
        except (ValueError, AttributeError):
            data = {}
        request_id = data.get("id") if isinstance(data, dict) else None
        if not isinstance(request_id, str) or not request_id:
            raise GaiaUnavailable(f"Gaia created a {RESOURCE} row without an id", response.status_code)
        return RowCreated(request_id)

    async def agent_token(self, agent_id: str) -> str:
        """The agent's delegated token (DELEGATION_SCOPE), cached per agent until it expires."""
        return await self._agent_auth(agent_id).token()

    def _agent_auth(self, agent_id: str) -> GaiaAuth:
        auth = self._agents.get(agent_id)
        if auth is None:
            auth = self._auth.for_agent(agent_id, DELEGATION_SCOPE)
            self._agents[agent_id] = auth
        return auth

    def _creator_auth(self, agent_id: str) -> GaiaAuth:
        auth = self._creators.get(agent_id)
        if auth is None:
            auth = self._auth.for_agent(agent_id, PROACTIVE_SCOPE)
            self._creators[agent_id] = auth
        return auth


def _reason_code(detail: str) -> str:
    """Gaia's reason code ("opted_out: ..." gives opted_out); empty when it gave none."""
    head, sep, _ = detail.partition(":")
    return head.strip() if sep and re.fullmatch(r"[a-z_]{1,40}", head.strip()) else ""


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
