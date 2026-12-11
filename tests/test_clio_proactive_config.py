"""The proactive config read from Gaia (HTTP faked), its defaults and its cache."""

import asyncio
import logging

import httpx
import pytest

from app.adapters.gaia_auth import GaiaAuth
from app.adapters.gaia_errors import GaiaUnavailable, InvalidRecordId
from app.adapters.gaia_proactive_config import GaiaProactiveConfigClient
from app.services.clio_proactive_config import ProactiveConfigService

BASE = "https://gaia.test"


def run(coro):
    return asyncio.run(coro)


class FakeGaia:
    def __init__(self, projectai=None, agent=None, doc=None, fail=None):
        self.projectai = projectai if projectai is not None else {"enabled": True, "agentId": "ag-1", "provider": "anthropic"}
        self.agent = agent if agent is not None else {"modelConfig": {"model": "m-x"}}
        self.doc = doc if doc is not None else {"aiOpenPerPerson": 2, "aiExpiryMinutes": 15, "aiDailyBudgetUsd": 1.5}
        self.fail = fail
        self.paths = []

    def handler(self, request):
        path = request.url.path
        if path == "/api/v1/token":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 3600})
        self.paths.append(path)
        if self.fail:
            return httpx.Response(self.fail, json={})
        if path.endswith("/projectai"):
            data = [{"type": "projectai", "id": "p", "attributes": self.projectai}] if self.projectai else []
            return httpx.Response(200, json={"data": data})
        attrs = self.agent if "/agent/" in path else self.doc
        return httpx.Response(200, json={"data": {"id": "x", "attributes": attrs}})


def client_for(gaia):
    http = httpx.AsyncClient(transport=httpx.MockTransport(gaia.handler))
    return GaiaProactiveConfigClient(http, GaiaAuth(http, BASE, "ares", "secret"))


def service(gaia, **kw):
    return ProactiveConfigService(client_for(gaia), **kw)


def test_reads_the_agent_provider_model_config_and_doc_limits():
    cfg = run(service(FakeGaia()).config_for("doc-1", "proj-1"))
    assert (cfg.agent_id, cfg.provider, cfg.model_config) == ("ag-1", "anthropic", {"model": "m-x"})
    assert (cfg.open_per_person, cfg.expiry_minutes, cfg.daily_budget_usd) == (2, 15, 1.5)


def test_null_limits_fall_back_to_the_defaults_and_the_budget_stays_null():
    gaia = FakeGaia(doc={"aiOpenPerPerson": None, "aiExpiryMinutes": None, "aiDailyBudgetUsd": None})
    cfg = run(service(gaia, default_open_per_person=5, default_expiry_minutes=45).config_for("d", "p"))
    assert (cfg.open_per_person, cfg.expiry_minutes, cfg.daily_budget_usd) == (5, 45, None)


def test_env_defaults(monkeypatch):
    monkeypatch.setenv("CLIO_PROACTIVE_OPEN_PER_PERSON", "7")
    monkeypatch.setenv("CLIO_PROACTIVE_EXPIRY_MINUTES", "bad")
    svc = ProactiveConfigService.from_env(client_for(FakeGaia(doc={})))
    cfg = run(svc.config_for("d", "p"))
    assert (cfg.open_per_person, cfg.expiry_minutes) == (7, 30)


@pytest.mark.parametrize("projectai", [{"enabled": False, "agentId": "ag-1"}, {"enabled": True, "agentId": None}])
def test_ai_disabled_or_no_agent_means_no_work(projectai):
    gaia = FakeGaia(projectai=projectai)
    assert run(service(gaia).config_for("d", "p")) is None
    assert not any("/agent/" in p or "/doc/" in p for p in gaia.paths)


def test_a_project_without_projectai_means_no_work():
    assert run(service(FakeGaia(projectai={})).config_for("d", "p")) is None


def test_gaia_down_means_no_run_logged_by_type_only(caplog):
    caplog.set_level(logging.WARNING)
    assert run(service(FakeGaia(fail=503)).config_for("d", "p")) is None
    assert "GaiaUnavailable" in caplog.text and "503" not in caplog.text


def test_failures_are_not_cached():
    gaia = FakeGaia(fail=503)
    svc = service(gaia)
    run(svc.config_for("d", "p"))
    gaia.fail = None
    assert run(svc.config_for("d", "p")) is not None


def test_cache_reuses_within_ttl_and_rereads_after():
    now = [0.0]
    gaia = FakeGaia()
    svc = service(gaia, ttl_seconds=10, clock=lambda: now[0])
    run(svc.config_for("d", "p"))
    n = len(gaia.paths)
    now[0] = 5
    run(svc.config_for("d", "p"))
    assert len(gaia.paths) == n
    now[0] = 11
    run(svc.config_for("d", "p"))
    assert len(gaia.paths) == 2 * n


def test_a_filter_breaking_id_is_refused():
    with pytest.raises(InvalidRecordId):
        run(client_for(FakeGaia()).read("d", "p)) or ((x"))


def test_a_malformed_id_means_no_run_through_the_service():
    assert run(service(FakeGaia()).config_for("d", "p)) or ((x")) is None


def test_a_zero_budget_stays_zero_not_unlimited():
    gaia = FakeGaia(doc={"aiOpenPerPerson": 2, "aiExpiryMinutes": 15, "aiDailyBudgetUsd": 0})
    assert run(service(gaia).config_for("d", "p")).daily_budget_usd == 0.0
