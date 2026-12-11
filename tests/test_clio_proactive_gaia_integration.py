"""Clio's proactive config read and row creation against a real Gaia, not the in-test fakes.

Skipped unless GAIA_URL, GAIA_CLIENT_ID and GAIA_CLIENT_SECRET (the ares service client) and GAIA_IT_DOC_ID,
GAIA_IT_PROJECT_ID, GAIA_IT_AGENT_ID and GAIA_IT_PERSON_ID (a doc in `mine` mode with the project's AI on, its
Projectai agent and a person who may use it) are set; see the Ares README. The default run and CI never call it.
The budget test also needs GAIA_IT_OVER_BUDGET_DOC_ID (a doc whose `aiDailyBudgetUsd` is already spent today) and
skips without it. The row test creates a proactive Docassist row and closes it failed. No tokens are logged.
"""

import asyncio
import os

import pytest

from app.adapters.gaia_docassist import GaiaDocassistClient
from app.adapters.gaia_proactive_config import GaiaProactiveConfigClient
from app.schemas.clio import DocassistReport, DocassistStatus, ReportStored
from app.schemas.clio_proactive import GaiaProactiveConfig, RowCreated, RowRefused
from app.services.clio_run_service import utc_now

ENV = {name: os.getenv(name, "") for name in (
    "GAIA_URL", "GAIA_CLIENT_ID", "GAIA_CLIENT_SECRET", "GAIA_IT_DOC_ID", "GAIA_IT_PROJECT_ID", "GAIA_IT_AGENT_ID",
    "GAIA_IT_PERSON_ID")}
OVER_BUDGET_DOC_ID = os.getenv("GAIA_IT_OVER_BUDGET_DOC_ID", "")

pytestmark = pytest.mark.skipif(
    not all(ENV.values()),
    reason="set GAIA_URL, GAIA_CLIENT_ID, GAIA_CLIENT_SECRET and GAIA_IT_DOC_ID, _PROJECT_ID, _AGENT_ID, _PERSON_ID")


def run(coro):
    return asyncio.run(coro)


async def with_docassist(body):
    client = GaiaDocassistClient.from_env()
    try:
        return await body(client)
    finally:
        await client.aclose()


def test_the_proactive_config_is_read_from_gaia():
    async def body():
        client = GaiaProactiveConfigClient.from_env()
        try:
            return await client.read(ENV["GAIA_IT_DOC_ID"], ENV["GAIA_IT_PROJECT_ID"])
        finally:
            await client.aclose()
    config = run(body())
    assert isinstance(config, GaiaProactiveConfig), "Gaia hides the project's AI, the agent or the doc"
    assert config.enabled is True and config.agent_id == ENV["GAIA_IT_AGENT_ID"]
    for limit in (config.open_per_person, config.expiry_minutes):
        assert limit is None or limit > 0
    assert config.daily_budget_usd is None or config.daily_budget_usd >= 0


def test_a_proactive_row_is_created_for_the_person_and_can_be_closed():
    async def body(client):
        row = await client.create_proactive(ENV["GAIA_IT_DOC_ID"], ENV["GAIA_IT_AGENT_ID"], ENV["GAIA_IT_PERSON_ID"])
        if not isinstance(row, RowCreated):
            return row, None
        report = DocassistReport(DocassistStatus.FAILED, "integration test", None, utc_now())
        return row, await client.report(row.request_id, ENV["GAIA_IT_AGENT_ID"], report)
    row, closed = run(with_docassist(body))
    assert isinstance(row, RowCreated), f"refused: {getattr(row, 'status', None)} {getattr(row, 'code', '')}"
    assert row.request_id and isinstance(closed, ReportStored)


@pytest.mark.skipif(not OVER_BUDGET_DOC_ID, reason="set GAIA_IT_OVER_BUDGET_DOC_ID to a doc whose daily budget is spent")
def test_a_proactive_row_over_the_doc_budget_is_refused_with_429_doc_budget():
    row = run(with_docassist(lambda c: c.create_proactive(OVER_BUDGET_DOC_ID, ENV["GAIA_IT_AGENT_ID"],
                                                          ENV["GAIA_IT_PERSON_ID"])))
    assert isinstance(row, RowRefused), "Gaia created a row on a doc over its budget"
    assert (row.status, row.code) == (429, "doc_budget")
