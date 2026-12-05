"""The Mnemosyne gateway against the in-test fake on loopback: facts, validate, the acted-for filter,
every failure as Unavailable, and nothing sensitive in the logs. No live Mnemosyne is called."""

import asyncio
import logging

import httpx
import pytest

from app.adapters.mnemosyne_client import MnemosyneClient
from app.schemas.knowledge import FactsResult, Unavailable, ValidateResult
from tests.fake_mnemosyne import REPO, SECRET_REPO, FakeMnemosyne

TOKEN = "agent-secret-token"
DRAFT = "| `isDeleted` | boolean |\nprivate draft words"


def run(coro):
    return asyncio.run(coro)


async def token_source(agent_id):
    return f"{TOKEN}-{agent_id}"


async def with_client(server, body, timeout=3.0, url=None):
    client = MnemosyneClient(httpx.AsyncClient(timeout=timeout), server.url if url is None else url, token_source)
    try:
        return await body(client)
    finally:
        await client.aclose()


def test_facts_ok_stale_and_bearer_is_the_agents_token():
    async def go():
        async with FakeMnemosyne(stale=True) as server:
            result = await with_client(server, lambda c: c.facts("model:Workspace", "user-7", "agent-1"))
            return result, server.requests
    result, requests = run(go())
    assert isinstance(result, FactsResult)
    assert result.status == "ok" and result.stale is True
    assert [f.predicate for f in result.facts] == ["has_field", "table"]
    assert result.facts[0].evidence[0].line_start == 52
    assert result.index[0].reasons == ["source_changed", "index_old"]
    assert requests[0][3]["Authorization"] == f"Bearer {TOKEN}-agent-1"


def test_facts_not_found_with_conventions():
    async def go():
        async with FakeMnemosyne() as server:
            return await with_client(server, lambda c: c.facts("Contact", "user-7", "agent-1", repository=REPO))
    result = run(go())
    assert result.status == "not_found" and result.facts == [] and result.stale is False
    convention = result.conventions[0]
    assert (convention.support, convention.total, convention.repository) == (61, 63, REPO)
    assert convention.exceptions[0].subject == "model:Activity"
    assert convention.evidence[0].path.endswith("Workspace.php")


def test_acted_for_is_sent_on_every_call_and_filters_repositories():
    async def go():
        async with FakeMnemosyne() as server:
            async def body(c):
                return [await c.facts("model:Vault", "user-7", "agent-1"),
                        await c.facts("model:Vault", "user-8", "agent-1"),
                        await c.validate(DRAFT, "user-7", "agent-1", subject="model:Contact"),
                        await c.facts("model:Workspace", "user-7", "agent-1", repository=SECRET_REPO)]
            results = await with_client(server, body)
            return results, server.requests
    results, requests = run(go())
    assert results[0].status == "not_found" and results[1].status == "ok"
    assert results[3].status == "not_found" and results[3].index == []
    assert [r[2]["actedFor"] for r in requests] == ["user-7", "user-8", "user-7", "user-7"]


def test_a_call_without_acted_for_is_never_sent():
    async def go():
        async with FakeMnemosyne() as server:
            result = await with_client(server, lambda c: c.facts("model:Workspace", "", "agent-1"))
            return result, server.requests
    result, requests = run(go())
    assert result == Unavailable("missing_acted_for") and requests == []


def test_validate_with_violations_and_position():
    async def go():
        async with FakeMnemosyne() as server:
            result = await with_client(server, lambda c: c.validate(DRAFT, "user-7", "a", subject="model:Contact"))
            return result, server.requests
    result, requests = run(go())
    assert isinstance(result, ValidateResult)
    assert result.valid is False and result.status == "ok"
    violation = result.violations[0]
    assert (violation.identifier, violation.expected) == ("isDeleted", "deleted")
    assert (violation.position.offset, violation.position.line, violation.position.column) == (30, 3, 4)
    assert (violation.support, violation.total) == (61, 63)
    assert requests[0][2]["subject"] == "model:Contact" and requests[0][2]["draft"] == DRAFT


def test_validate_clean_draft_and_valid_null_without_an_index():
    async def go():
        async with FakeMnemosyne(viewers={}) as server:
            nothing = await with_client(server, lambda c: c.validate("`deleted`", "user-7", "a"))
        async with FakeMnemosyne() as server:
            clean = await with_client(server, lambda c: c.validate("`deleted`", "user-7", "a"))
        return nothing, clean
    nothing, clean = run(go())
    assert nothing.valid is None and nothing.violations == [] and nothing.index == []
    assert clean.valid is True and clean.violations == []


def test_validate_stale():
    async def go():
        async with FakeMnemosyne(stale=True) as server:
            return await with_client(server, lambda c: c.validate(DRAFT, "user-7", "a"))
    result = run(go())
    assert result.stale is True and result.index[0].stale is True


@pytest.mark.parametrize("status", [400, 401, 403, 413, 503])
def test_every_error_status_is_unavailable(status):
    async def go():
        async with FakeMnemosyne() as server:
            server.fail_with = status
            facts = await with_client(server, lambda c: c.facts("model:Workspace", "user-7", "a"))
            validate = await with_client(server, lambda c: c.validate(DRAFT, "user-7", "a"))
            return facts, validate
    facts, validate = run(go())
    assert facts == validate == Unavailable(f"http_{status}")


def test_unparseable_and_off_contract_answers_are_unavailable():
    async def go():
        async with FakeMnemosyne() as server:
            server.fail_with = "garbage"
            garbage = await with_client(server, lambda c: c.facts("model:Workspace", "user-7", "a"))
        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"status": "maybe"}))) as http:
            odd = await MnemosyneClient(http, "http://m", token_source).facts("x", "user-7", "a")
        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json=[1]))) as http:
            listed = await MnemosyneClient(http, "http://m", token_source).validate("x", "user-7", "a")
        return garbage, odd, listed
    garbage, odd, listed = run(go())
    assert garbage == odd == listed == Unavailable("bad_answer")


def test_timeout_network_error_and_token_failure_are_unavailable():
    async def go():
        async with FakeMnemosyne() as server:
            server.delay = 1.0
            timeout = await with_client(server, lambda c: c.facts("model:Workspace", "user-7", "a"), timeout=0.1)

        async def no_token(agent_id):
            raise RuntimeError("Gaia down")
        async with FakeMnemosyne() as server:
            async with httpx.AsyncClient() as http:
                token = await MnemosyneClient(http, server.url, no_token).facts("x", "user-7", "a")
        async with httpx.AsyncClient(timeout=1.0) as http:
            network = await MnemosyneClient(http, "http://127.0.0.1:1", token_source).facts("x", "user-7", "a")
        return timeout, token, network
    timeout, token, network = run(go())
    assert timeout == Unavailable("timeout")
    assert token == Unavailable("token_error")
    assert network.reason in ("network", "timeout")


def test_unset_url_is_unavailable_and_logged_once(caplog):
    async def go():
        async with httpx.AsyncClient() as http:
            client = MnemosyneClient(http, "", token_source)
            return [await client.facts("x", "user-7", "a"), await client.validate("x", "user-7", "a")]
    with caplog.at_level(logging.WARNING):
        results = run(go())
    assert results == [Unavailable("not_configured")] * 2
    assert len([r for r in caplog.records if "MNEMOSYNE_URL" in r.getMessage()]) == 1


def test_logs_hold_no_token_draft_or_facts(caplog):
    async def go():
        async with FakeMnemosyne() as server:
            await with_client(server, lambda c: c.facts("model:Workspace", "user-7", "a"))
            server.fail_with = 503
            await with_client(server, lambda c: c.validate(DRAFT, "user-7", "a"))
    with caplog.at_level(logging.DEBUG, logger="app.adapters.mnemosyne_client"):
        run(go())
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "http_503" in text
    for secret in (TOKEN, "private draft", "isDeleted", "workspaces"):
        assert secret not in text


def test_from_env_reads_url_and_timeout(monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_URL", "http://m.test/")
    monkeypatch.setenv("MNEMOSYNE_TIMEOUT_SECONDS", "bogus")

    async def go():
        client = MnemosyneClient.from_env(token_source)
        try:
            return client._base_url, client._http.timeout.read
        finally:
            await client.aclose()
    assert run(go()) == ("http://m.test", 3.0)


def test_token_source_that_hangs_is_unavailable_within_the_timeout():
    async def slow_token(agent_id):
        await asyncio.sleep(5)

    async def go():
        async with FakeMnemosyne() as server:
            client = MnemosyneClient(httpx.AsyncClient(), server.url, slow_token, timeout=0.2)
            try:
                return await client.facts("model:Workspace", "user-7", "a")
            finally:
                await client.aclose()
    result = run(go())
    assert result == Unavailable("token_timeout")


def test_blank_acted_for_and_blank_subject_are_never_sent():
    async def go():
        async with FakeMnemosyne() as server:
            blank = await with_client(server, lambda c: c.facts("model:Workspace", "  ", "a"))
            no_subject = await with_client(server, lambda c: c.facts(" ", "user-7", "a"))
            return blank, no_subject, server.requests
    blank, no_subject, requests = run(go())
    assert blank == Unavailable("missing_acted_for") and no_subject == Unavailable("missing_subject")
    assert requests == []


def test_network_error_is_network():
    def refuse(request):
        raise httpx.ConnectError("refused")

    async def go():
        client = MnemosyneClient(httpx.AsyncClient(transport=httpx.MockTransport(refuse)), "http://x", token_source)
        try:
            return await client.facts("model:Workspace", "user-7", "a")
        finally:
            await client.aclose()
    assert run(go()) == Unavailable("network")


@pytest.mark.parametrize("value,expected", [("0", 3.0), ("-2", 3.0), ("abc", 3.0), ("1.5", 1.5), ("", 3.0)])
def test_timeout_from_env(monkeypatch, value, expected):
    from app.adapters.mnemosyne_client import _timeout_from_env
    monkeypatch.setenv("MNEMOSYNE_TIMEOUT_SECONDS", value)
    assert _timeout_from_env() == expected


def test_stale_that_is_not_a_boolean_is_bad_answer():
    def answer(request):
        return httpx.Response(200, json={"subject": "s", "status": "ok", "facts": [], "conventions": [],
                                         "index": [], "stale": "false"})

    async def go():
        client = MnemosyneClient(httpx.AsyncClient(transport=httpx.MockTransport(answer)), "http://x", token_source)
        try:
            return await client.facts("s", "user-7", "a")
        finally:
            await client.aclose()
    assert run(go()) == Unavailable("bad_answer")


def test_client_satisfies_the_knowledge_port():
    from app.services.knowledge_ports import KnowledgeSource
    client = MnemosyneClient(httpx.AsyncClient(), "http://x", token_source)
    assert callable(client.facts) and callable(client.validate)
    source: KnowledgeSource = client  # noqa: F841 (static check)
