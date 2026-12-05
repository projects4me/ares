"""The Mnemosyne gateway and Clio's grounding against a real Mnemosyne (contract v1), not the in-test fake.

Skipped unless MNEMOSYNE_IT_URL, MNEMOSYNE_IT_TOKEN (an agent token) and MNEMOSYNE_IT_ACTED_FOR (a user id who
sees an indexed Gaia repository) are set; see the Ares README. The default run and CI never call it.
Optional: MNEMOSYNE_IT_MODEL (a model the index knows, default Workspace), MNEMOSYNE_IT_NEW_SUBJECT (one it
does not know), MNEMOSYNE_IT_BAD_DRAFT / MNEMOSYNE_IT_GOOD_DRAFT (a draft that breaks a field-role convention and
its rewrite; the defaults assume an index with a `deleted` field-role convention), MNEMOSYNE_IT_NO_REPO_ACTED_FOR
(a user who sees no repository). Assertion messages carry statuses and counts only and the token never appears in
an assertion; on a failure pytest may still show compared values, so do not run with -l/--showlocals and do not
share the output from a real index.
"""

import asyncio
import logging
import os

import httpx
import pytest

from app.adapters.base_ai_adapter import BaseAIAdapter, StreamResult
from app.adapters.mnemosyne_client import MnemosyneClient
from app.schemas.grounding import NOTHING_VISIBLE, STALE, UNAVAILABLE
from app.schemas.knowledge import FactsResult, ValidateResult
from app.services.clio_evidence_counter import CountingEvidenceSink
from app.services.clio_grounding import ClioGrounding
from app.services.clio_settings import ClioSettings, ModelPrice
from app.services.clio_usage import UsageMeter

URL = os.getenv("MNEMOSYNE_IT_URL", "")
TOKEN = os.getenv("MNEMOSYNE_IT_TOKEN", "")
ACTED_FOR = os.getenv("MNEMOSYNE_IT_ACTED_FOR", "")
MODEL = os.getenv("MNEMOSYNE_IT_MODEL", "Workspace")
NEW_SUBJECT = os.getenv("MNEMOSYNE_IT_NEW_SUBJECT", "ClioIntegrationTestUnknownModel")
BAD_DRAFT = os.getenv("MNEMOSYNE_IT_BAD_DRAFT", "<p>Rows are hidden with <code>isDeleted</code>.</p>")
GOOD_DRAFT = os.getenv("MNEMOSYNE_IT_GOOD_DRAFT", "<p>Rows are hidden with <code>deleted</code>.</p>")
NO_REPO_ACTED_FOR = os.getenv("MNEMOSYNE_IT_NO_REPO_ACTED_FOR", "")
AGENT_ID = "clio-integration-test"
SETTINGS = ClioSettings(model="m1", prices={"m1": ModelPrice(3.0, 15.0)})

pytestmark = pytest.mark.skipif(
    not (URL and TOKEN and ACTED_FOR),
    reason="set MNEMOSYNE_IT_URL, MNEMOSYNE_IT_TOKEN and MNEMOSYNE_IT_ACTED_FOR to run against a real Mnemosyne")


def run(coro):
    return asyncio.run(coro)


async def token_source(agent_id):
    return TOKEN


class RewriteModel(BaseAIAdapter):
    """Answers the grounding's one rewrite with GOOD_DRAFT; no live model is called."""

    async def chat(self, message, **kwargs):
        raise NotImplementedError

    async def chat_stream(self, messages, **kwargs):
        yield GOOD_DRAFT
        yield StreamResult(input_tokens=1, output_tokens=1, stop_reason="end_turn")

    def get_provider_name(self):
        return "fake"

    async def health_check(self):
        return {}

    async def authenticate(self):
        return {}


def unavailable(result):
    return f"unavailable: {getattr(result, 'reason', None)}"


async def with_client(body):
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO line carries subject and actedFor
    client = MnemosyneClient(httpx.AsyncClient(timeout=10.0), URL, token_source, 10.0)
    try:
        return await body(client)
    finally:
        await client.aclose()


async def with_grounding(body):
    sink = CountingEvidenceSink()

    async def inner(client):
        return await body(client, ClioGrounding(client, RewriteModel(), sink))
    return await with_client(inner), sink


def test_facts_for_a_known_model_have_sources_and_support_counts():
    result = run(with_client(lambda c: c.facts(MODEL, ACTED_FOR, AGENT_ID)))
    assert isinstance(result, FactsResult), unavailable(result)
    assert result.status == "ok" and result.facts
    assert all(f.evidence for f in result.facts), "every fact names its source"
    assert all(e.path and e.line_start >= 1 for f in result.facts for e in f.evidence)
    assert result.index and all(i.repository for i in result.index)
    for convention in result.conventions:
        assert 0 < convention.support <= convention.total


def test_a_new_subject_is_not_found_with_the_workspace_conventions():
    result = run(with_client(lambda c: c.facts(NEW_SUBJECT, ACTED_FOR, AGENT_ID)))
    assert isinstance(result, FactsResult), unavailable(result)
    assert result.status == "not_found" and result.facts == []
    assert result.conventions, "a new subject still gets the conventions to follow"
    assert all(0 < c.support <= c.total for c in result.conventions)


def test_validate_flags_a_field_role_violation_and_passes_the_rewrite():
    async def body(client):
        return (await client.validate(BAD_DRAFT, ACTED_FOR, AGENT_ID),
                await client.validate(GOOD_DRAFT, ACTED_FOR, AGENT_ID))
    first, second = run(with_client(body))
    assert isinstance(first, ValidateResult), unavailable(first)
    assert isinstance(second, ValidateResult), unavailable(second)
    assert first.valid is False and first.violations
    violation = first.violations[0]
    assert violation.rule and violation.role and violation.expected and violation.total >= violation.support > 0
    assert violation.position.line >= 1 and violation.evidence
    assert second.valid is True and second.violations == []


def test_grounding_rewrites_a_violating_draft_into_a_grounded_one():
    async def body(client, grounding):
        knowledge = await grounding.knowledge([MODEL], ACTED_FOR, AGENT_ID)
        meter = UsageMeter(SETTINGS)
        return knowledge, await grounding.check(BAD_DRAFT, knowledge, ACTED_FOR, AGENT_ID, meter)
    (knowledge, checked), sink = run(with_grounding(body))
    assert knowledge.block and knowledge.sources
    rewritten_ok = checked.rewritten and checked.html.strip() == GOOD_DRAFT.strip()
    assert rewritten_ok, "the violating draft was not rewritten into the good one"
    assert UNAVAILABLE not in checked.result.reasons
    assert sink.counts.grounded + sink.counts.ungrounded == 1


@pytest.mark.skipif(not NO_REPO_ACTED_FOR, reason="set MNEMOSYNE_IT_NO_REPO_ACTED_FOR to a user who sees no repository")
def test_a_person_who_sees_no_repository_gets_nothing_and_an_ungrounded_result():
    async def body(client, grounding):
        knowledge = await grounding.knowledge([MODEL], NO_REPO_ACTED_FOR, AGENT_ID)
        checked = await grounding.check(GOOD_DRAFT, knowledge, NO_REPO_ACTED_FOR, AGENT_ID, UsageMeter(SETTINGS))
        facts = await client.facts(MODEL, NO_REPO_ACTED_FOR, AGENT_ID)
        return facts, knowledge, checked
    (facts, knowledge, checked), _ = run(with_grounding(body))
    assert isinstance(facts, FactsResult), unavailable(facts)
    assert facts.status == "not_found" and facts.facts == [] and not facts.index
    assert knowledge.block == "" and NOTHING_VISIBLE in knowledge.reasons
    assert checked.result.grounded is False and NOTHING_VISIBLE in checked.result.reasons


def test_stale_answers_are_ungrounded_when_the_index_reports_stale():
    async def body(client, grounding):
        facts = await client.facts(MODEL, ACTED_FOR, AGENT_ID)
        if not (isinstance(facts, FactsResult) and facts.stale):
            return facts, None
        return facts, await grounding.knowledge([MODEL], ACTED_FOR, AGENT_ID)
    (facts, knowledge), _ = run(with_grounding(body))
    if knowledge is None:
        pytest.skip("the index is not stale; let a Gaia commit land after the last index run to exercise this")
    assert any(i.stale and i.reasons for i in facts.index)
    assert STALE in knowledge.reasons
