"""A doc's AI mode and opt-outs, read as the ares service client. Gaia is faked."""

import asyncio
from urllib.parse import parse_qs

import httpx
import pytest

from app.adapters.gaia_auth import CLIENT_CREDENTIALS_GRANT, GaiaAuth
from app.adapters.gaia_doc_ai import MAX_PAGES, GaiaDocAIClient
from app.adapters.gaia_errors import GaiaAuthError, GaiaUnavailable

BASE = "https://gaia.test"


class FakeGaia:
    def __init__(self):
        self.requests = []
        self.responses = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/api/v1/token":
            return httpx.Response(200, json={"access_token": "service-token", "expires_in": 3600})
        status, body = self.responses.pop(0)
        return httpx.Response(status, json=body)

    def api_requests(self):
        return [r for r in self.requests if r.url.path != "/api/v1/token"]


@pytest.fixture
def gaia():
    return FakeGaia()


@pytest.fixture
def client(gaia):
    http = httpx.AsyncClient(transport=httpx.MockTransport(gaia.handler))
    return GaiaDocAIClient(http, GaiaAuth(http, BASE, "ares-client", "secret"))


def run(coro):
    return asyncio.run(coro)


def opt_outs(*user_ids):
    return {"data": [{"type": "docaioptout", "id": f"o-{u}", "attributes": {"docId": "doc-1", "userId": u}}
                     for u in user_ids]}


@pytest.mark.parametrize("mode", ["off", "asked", "mine", "everywhere"])
def test_reads_the_docs_ai_mode_as_the_service(gaia, client, mode):
    gaia.responses.append((200, {"data": {"type": "doc", "id": "doc-1", "attributes": {"aiMode": mode}}}))
    assert run(client.ai_mode("doc-1")) == mode
    [get] = gaia.api_requests()
    assert get.method == "GET" and get.url.path == "/api/v1/doc/doc-1"
    assert get.headers["Authorization"] == "Bearer service-token"
    [token] = [r for r in gaia.requests if r.url.path == "/api/v1/token"]
    assert parse_qs(token.content.decode())["grant_type"] == [CLIENT_CREDENTIALS_GRANT]


@pytest.mark.parametrize("status, body", [
    (404, {"errors": [{"detail": "not found"}]}),
    (403, {"errors": [{"detail": "forbidden"}]}),
    (200, {"data": {"type": "doc", "id": "doc-1", "attributes": {"aiMode": "sometimes"}}}),
    (200, {"data": {"type": "doc", "id": "doc-1", "attributes": {}}}),
])
def test_a_hidden_doc_or_an_unknown_mode_is_off(gaia, client, status, body):
    gaia.responses.append((status, body))
    assert run(client.ai_mode("doc-1")) == "off"


def test_gaia_down_on_the_mode_raises(gaia, client):
    gaia.responses.append((503, {"errors": [{"detail": "down"}]}))
    with pytest.raises(GaiaUnavailable):
        run(client.ai_mode("doc-1"))


def test_reads_the_opt_outs_of_the_doc_page_by_page_until_an_empty_page(gaia, client):
    gaia.responses += [(200, opt_outs("user-1", "user-2")), (200, opt_outs("user-3")), (200, {"data": []})]
    assert run(client.opted_out("doc-1")) == frozenset({"user-1", "user-2", "user-3"})
    gets = gaia.api_requests()
    assert [r.url.path for r in gets] == ["/api/v1/docaioptout"] * 3
    assert gets[0].url.params["query"] == "((Docaioptout.docId : doc-1))"
    assert [r.url.params["page"] for r in gets] == ["1", "2", "3"]


def test_an_empty_list_without_data_means_nobody_opted_out(gaia, client):
    gaia.responses.append((200, {"links": {}}))
    assert run(client.opted_out("doc-1")) == frozenset()


@pytest.mark.parametrize("body", [{"data": {"not": "a list"}}, opt_outs(""), ["not", "an object"]])
def test_a_malformed_opt_out_list_raises(gaia, client, body):
    gaia.responses.append((200, body))
    with pytest.raises(GaiaUnavailable):
        run(client.opted_out("doc-1"))


def test_an_opt_out_list_past_the_last_page_raises_rather_than_being_cut(gaia, client):
    gaia.responses += [(200, opt_outs(f"user-{n}")) for n in range(MAX_PAGES)]
    with pytest.raises(GaiaUnavailable):
        run(client.opted_out("doc-1"))


def test_a_refused_opt_out_read_raises(gaia, client):
    gaia.responses.append((403, {"errors": [{"detail": "forbidden"}]}))
    with pytest.raises(GaiaAuthError):
        run(client.opted_out("doc-1"))


@pytest.mark.parametrize("doc_id", ["doc-1)) OR ((x : y", "doc:1", "a b"])
def test_an_id_that_could_change_the_opt_out_query_is_refused(client, doc_id):
    with pytest.raises(ValueError):
        run(client.opted_out(doc_id))
