"""Clio's proactive outcomes and conflict notes against a real Mnemosyne (contract v1), not the in-test fake.

Skipped unless MNEMOSYNE_IT_URL, MNEMOSYNE_IT_TOKEN (an agent token) and MNEMOSYNE_IT_ACTED_FOR are set (the same
variables as test_mnemosyne_integration.py; see the Ares README). The default run and CI never call it.
The conflict test also needs MNEMOSYNE_IT_CONFLICT_SUBJECT (a subject with a doc-vs-fact conflict) and
MNEMOSYNE_IT_CONFLICT_DOC_ID (the id of the doc whose claim is one side of it), and skips without them.
Assertion messages carry statuses only; the token never appears in an assertion. Do not run with -l/--showlocals.
"""

import asyncio
import logging
import os
import uuid

import httpx
import pytest

from app.adapters.mnemosyne_client import MnemosyneClient
from app.schemas.collab_doc_view import FeedBlock
from app.schemas.knowledge import ConflictsResult, LearnStored
from app.services.clio_conflict_notes import build_note

RUN_ID = uuid.uuid4().hex[:8]

URL = os.getenv("MNEMOSYNE_IT_URL", "")
TOKEN = os.getenv("MNEMOSYNE_IT_TOKEN", "")
ACTED_FOR = os.getenv("MNEMOSYNE_IT_ACTED_FOR", "")
CONFLICT_SUBJECT = os.getenv("MNEMOSYNE_IT_CONFLICT_SUBJECT", "")
CONFLICT_DOC_ID = os.getenv("MNEMOSYNE_IT_CONFLICT_DOC_ID", "")
AGENT_ID = "clio-integration-test"

pytestmark = pytest.mark.skipif(
    not (URL and TOKEN and ACTED_FOR),
    reason="set MNEMOSYNE_IT_URL, MNEMOSYNE_IT_TOKEN and MNEMOSYNE_IT_ACTED_FOR to run against a real Mnemosyne")


async def token_source(agent_id):
    return TOKEN


async def with_client(body):
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO line carries subject and actedFor
    client = MnemosyneClient(httpx.AsyncClient(timeout=10.0), URL, token_source, 10.0)
    try:
        return await body(client)
    finally:
        await client.aclose()


def run(coro):
    return asyncio.run(coro)


def outcome(kind: str, suggested: str, kept: str) -> dict:
    return {"suggestionId": f"clio-it-{uuid.uuid4()}", "projectId": f"clio-it-project-{RUN_ID}", "docId": f"clio-it-doc-{RUN_ID}",
            "mode": "proactive", "outcome": kind, "grounded": True, "suggested": suggested, "kept": kept}


@pytest.mark.parametrize("kind,kept", [("accepted", "The issue model has a deleted flag."),
                                       ("edited", "The issue model has a deleted field."),
                                       ("expired", "")])
def test_learn_takes_a_proactive_outcome(kind, kept):
    payload = outcome(kind, "The issue model has a deleted flag.", kept)
    answer = run(with_client(lambda c: c.learn(payload, AGENT_ID)))
    assert isinstance(answer, LearnStored), f"unavailable: {getattr(answer, 'reason', None)}"


def test_learn_marks_the_same_outcome_sent_twice_as_a_duplicate():
    payload = outcome("accepted", "Text.", "Text.")

    async def body(client):
        return await client.learn(payload, AGENT_ID), await client.learn(payload, AGENT_ID)
    first, second = run(with_client(body))
    assert isinstance(first, LearnStored) and isinstance(second, LearnStored)
    assert second.duplicate is True


@pytest.mark.skipif(not (CONFLICT_SUBJECT and CONFLICT_DOC_ID),
                    reason="set MNEMOSYNE_IT_CONFLICT_SUBJECT and MNEMOSYNE_IT_CONFLICT_DOC_ID to a doc-vs-fact conflict")
def test_a_doc_vs_fact_conflict_becomes_a_note_on_the_block_that_says_it():
    answer = run(with_client(lambda c: c.conflicts(CONFLICT_SUBJECT, ACTED_FOR, AGENT_ID)))
    assert isinstance(answer, ConflictsResult), f"unavailable: {getattr(answer, 'reason', None)}"
    assert answer.conflicts, "the index reports no conflict for the subject"
    quotes = [s.quote.strip() for c in answer.conflicts for s in c.sides
              if s.role == "claim" and s.source is not None and s.source.type == "doc"
              and s.source.id == CONFLICT_DOC_ID and s.quote.strip()]
    assert quotes, "no conflict has a claim side from the doc"
    block = FeedBlock("b1", "h1", "paragraph", f"Intro. {quotes[0]} Outro.", {}, None)
    notes = [n for n in (build_note(c, CONFLICT_DOC_ID, [block]) for c in answer.conflicts) if n is not None]
    assert notes and notes[0].block_id == "b1" and notes[0].severity == "warning"
    assert block.text[notes[0].start:notes[0].end] == quotes[0]

