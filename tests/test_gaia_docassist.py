"""The Docassist gateway: PATCHes a row as the agent, with a token from the agent-delegation grant."""

import asyncio
import json
import logging
from urllib.parse import parse_qs

import httpx
import pytest

from app.adapters.gaia_auth import AGENT_DELEGATION_GRANT, GaiaAuth
from app.adapters.gaia_docassist import DELEGATION_SCOPE, GaiaDocassistClient
from app.adapters.gaia_errors import GaiaAuthError, GaiaRequestRejected, GaiaUnavailable
from app.schemas.clio import ClioUsage, DocassistReport, DocassistStatus, ReportRefused, ReportStored

BASE = "https://gaia.test"
SECRET = "s3cret-value"
DONE = DocassistReport(DocassistStatus.DONE, None, ClioUsage(1200, 340, 0.0123), "2026-12-04 10:00:00")


class FakeGaia:
    def __init__(self):
        self.requests = []
        self.tokens_issued = 0
        self.token_status = 200
        self.responses = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/api/v1/token":
            if self.token_status != 200:
                return httpx.Response(self.token_status, json={"error": "invalid_grant"})
            self.tokens_issued += 1
            return httpx.Response(200, json={"access_token": f"agent-token-{self.tokens_issued}",
                                             "expires_in": 3600, "token_type": "Bearer"})
        status, body = self.responses.pop(0)
        return httpx.Response(status, json=body)

    def token_forms(self):
        return [parse_qs(r.content.decode()) for r in self.requests if r.url.path == "/api/v1/token"]

    def api_requests(self):
        return [r for r in self.requests if r.url.path != "/api/v1/token"]


@pytest.fixture
def gaia():
    return FakeGaia()


@pytest.fixture
def client(gaia):
    http = httpx.AsyncClient(transport=httpx.MockTransport(gaia.handler))
    return GaiaDocassistClient(http, GaiaAuth(http, BASE, "ares-client", SECRET))


def run(coro):
    return asyncio.run(coro)


def test_patches_the_row_with_status_usage_and_finish_date(gaia, client):
    gaia.responses.append((200, {"data": {"type": "docassist", "id": "req-1", "attributes": {"status": "done"}}}))
    assert run(client.report("req-1", "agent-clio", DONE)) == ReportStored("req-1")
    [patch] = gaia.api_requests()
    assert patch.method == "PATCH" and patch.url.path == "/api/v1/docassist/req-1"
    assert patch.headers["Authorization"] == "Bearer agent-token-1"
    assert json.loads(patch.content) == {"data": {"type": "docassist", "id": "req-1", "attributes": {
        "status": "done", "inputTokens": 1200, "outputTokens": 340, "costUsd": 0.0123,
        "dateFinished": "2026-12-04 10:00:00"}}}


def test_running_sends_the_status_only(gaia, client):
    gaia.responses.append((200, {"data": {}}))
    run(client.report("req-1", "agent-clio", DocassistReport(DocassistStatus.RUNNING)))
    assert json.loads(gaia.api_requests()[0].content)["data"]["attributes"] == {"status": "running"}


def test_failed_sends_its_reason(gaia, client):
    gaia.responses.append((200, {"data": {}}))
    report = DocassistReport(DocassistStatus.FAILED, "The writer model is unavailable", ClioUsage(), "2026-12-04 10:00:00")
    run(client.report("req-1", "agent-clio", report))
    attributes = json.loads(gaia.api_requests()[0].content)["data"]["attributes"]
    assert attributes["status"] == "failed" and attributes["reason"] == "The writer model is unavailable"


def test_signs_in_through_the_agent_delegation_grant(gaia, client):
    gaia.responses.append((200, {"data": {}}))
    run(client.report("req-1", "agent-clio", DONE))
    [form] = gaia.token_forms()
    assert form == {"grant_type": [AGENT_DELEGATION_GRANT], "agent_id": ["agent-clio"],
                    "scope": [DELEGATION_SCOPE], "client_id": ["ares-client"], "client_secret": [SECRET]}
    assert DELEGATION_SCOPE == "doc.get docassist.get docassist.update user.get"


def test_reuses_an_agents_token_and_signs_in_per_agent(gaia, client):
    gaia.responses.extend([(200, {"data": {}})] * 3)

    async def scenario():
        await client.report("req-1", "agent-clio", DONE)
        await client.report("req-2", "agent-clio", DONE)
        await client.report("req-3", "agent-other", DONE)

    run(scenario())
    assert [f["agent_id"] for f in gaia.token_forms()] == [["agent-clio"], ["agent-other"]]
    assert [r.headers["Authorization"] for r in gaia.api_requests()] == [
        "Bearer agent-token-1", "Bearer agent-token-1", "Bearer agent-token-2"]


def test_a_401_gets_a_fresh_agent_token_and_retries_once(gaia, client):
    gaia.responses.extend([(401, {"errors": [{"detail": "expired"}]}), (200, {"data": {}})])
    assert run(client.report("req-1", "agent-clio", DONE)) == ReportStored("req-1")
    assert [r.headers["Authorization"] for r in gaia.api_requests()] == [
        "Bearer agent-token-1", "Bearer agent-token-2"]


@pytest.mark.parametrize("status", [404, 409])
def test_a_missing_row_or_a_backward_move_is_refused(gaia, client, status):
    gaia.responses.append((status, {"errors": [{"detail": "no"}]}))
    assert run(client.report("req-1", "agent-clio", DONE)) == ReportRefused("req-1", status)


@pytest.mark.parametrize("status, error", [(403, GaiaAuthError), (422, GaiaRequestRejected),
                                           (503, GaiaUnavailable)])
def test_other_failures_raise(gaia, client, status, error):
    gaia.responses.append((status, {"errors": [{"detail": "nope"}]}))
    with pytest.raises(error):
        run(client.report("req-1", "agent-clio", DONE))


def test_a_refused_delegation_raises_without_the_secret(gaia, client, caplog):
    gaia.token_status = 401
    with caplog.at_level(logging.DEBUG), pytest.raises(GaiaAuthError) as raised:
        run(client.report("req-1", "agent-clio", DONE))
    assert SECRET not in str(raised.value) and SECRET not in caplog.text
    assert gaia.api_requests() == []


def test_an_agent_id_is_required(client):
    with pytest.raises(ValueError):
        run(client.report("req-1", "", DONE))


def test_the_agent_token_is_never_logged(gaia, client, caplog):
    gaia.responses.append((200, {"data": {}}))
    with caplog.at_level(logging.DEBUG):
        run(client.report("req-1", "agent-clio", DONE))
    assert "agent-token-1" not in caplog.text
    assert "Signed in to Gaia as ares-client for agent agent-clio" in caplog.text


def test_agent_token_is_the_delegated_token_shared_with_report(gaia, client):
    gaia.responses.append((200, {"data": {}}))
    assert run(client.agent_token("agent-clio")) == "agent-token-1"
    run(client.report("req-1", "agent-clio", DocassistReport(DocassistStatus.RUNNING)))
    assert gaia.tokens_issued == 1
    [form] = gaia.token_forms()
    assert form["grant_type"] == [AGENT_DELEGATION_GRANT] and form["agent_id"] == ["agent-clio"]
    assert form["scope"] == [DELEGATION_SCOPE]


def test_doc_title_reads_the_doc_as_the_agent(client, gaia):
    gaia.responses = [(200, {"data": {"type": "doc", "id": "d1", "attributes": {"title": "Plan"}}})]
    assert run(client.doc_title("d1", "agent-1")) == "Plan"
    request = gaia.api_requests()[0]
    assert (request.method, request.url.path) == ("GET", "/api/v1/doc/d1")
    assert request.headers["authorization"] == "Bearer agent-token-1"


@pytest.mark.parametrize("status", [403, 404])
def test_doc_title_is_empty_when_refused(client, gaia, status):
    gaia.responses = [(status, {"errors": []})]
    assert run(client.doc_title("d1", "agent-1")) == ""


def test_doc_title_raises_on_a_gaia_failure(client, gaia):
    gaia.responses = [(500, {"errors": []})]
    with pytest.raises(GaiaUnavailable):
        run(client.doc_title("d1", "agent-1"))


def test_one_ares_credential_serves_search_sync_and_the_delegation_grant(gaia, client):
    """No second credential: the service token and the agent token are both signed in as the ares client."""
    gaia.responses.append((200, {"data": {}}))
    run(client.report("req-1", "agent-clio", DONE))
    run(client._auth.token())
    delegation, service = gaia.token_forms()
    assert service["grant_type"] == ["client_credentials"]
    assert delegation["grant_type"] == [AGENT_DELEGATION_GRANT]
    for form in (delegation, service):
        assert form["client_id"] == ["ares-client"] and form["client_secret"] == [SECRET]
