"""The Clio Review handler grounded in Mnemosyne: fake Mnemosyne (loopback), scripted model and fake session.
Rules in the prompt, a replacement rewritten once, a violation left marked ungrounded, and Mnemosyne being down
never blocking the review."""

import asyncio
import json

import httpx

from app.adapters.mnemosyne_client import MnemosyneClient
from app.schemas.clio import DocassistStatus
from app.schemas.collab_intents import ReplaceText
from app.schemas.grounding import UNAVAILABLE, VIOLATION_LEFT
from app.services import docs_prompts
from app.services.clio_evidence_counter import CountingEvidenceSink
from app.services.clio_grounding import ClioGrounding
from app.services.clio_review_handler import ClioReviewHandler
from app.services.clio_session_pipeline import CollabClioPipeline
from tests.fake_mnemosyne import FakeMnemosyne
from tests.test_clio_ask_grounding import GOOD, ScriptedModel, token_source
from tests.test_clio_ask_handler import A, B, FakeConnector, FakeTitles, _block, _view
from tests.test_clio_review_handler import SETTINGS, FakeSession, finding
from tests.test_clio_review_handler import request as base_request

def request():
    return base_request().model_copy(update={"actedFor": "user-7"})


QUOTE = "Rows are hidden with isDeleted."
BAD_REPLACEMENT = "Rows are hidden by isDeleted."
FIXED = "Rows are hidden with deleted."


def doc():
    return _view(_block(A, "Overview", type_="heading"), _block(B, "The `Workspace` table: " + QUOTE))


def findings(**kwargs):
    return json.dumps({"findings": [finding(QUOTE, "inconsistency", "wrong field", **kwargs)]})


def run_review(model, configure=None, url=None):
    holder = {}

    async def go():
        async with FakeMnemosyne() as server:
            if configure:
                configure(server)
            holder["requests"] = server.requests
            return await _review(url or server.url, model)

    if url:
        outcome, session, sink = asyncio.run(_review(url, model))
        return outcome, session, sink, []
    outcome, session, sink = asyncio.run(go())
    return outcome, session, sink, holder["requests"]


async def _review(url, model):
    session, sink = FakeSession(doc()), CountingEvidenceSink()
    client = MnemosyneClient(httpx.AsyncClient(timeout=1.0), url, token_source, 1.0)
    handler = ClioReviewHandler(model, FakeTitles(), ClioGrounding(client, model, sink))
    pipeline = CollabClioPipeline(FakeConnector(session), {"review": handler}, SETTINGS)
    try:
        return await pipeline.run(request()), session, sink
    finally:
        await client.aclose()


def proposed(session):
    return [c[1][0] for c in session.calls if c[0] == "propose"]


def test_the_rules_go_into_the_review_prompt_and_a_clean_replacement_is_grounded():
    model = ScriptedModel(findings(replacement=FIXED))
    outcome, session, sink, requests = run_review(model)
    assert outcome.status == DocassistStatus.DONE
    assert "<knowledge>" in model.calls[0] and "soft_delete" in model.calls[0]
    assert docs_prompts.KNOWLEDGE_RULE in model.systems[0]
    assert len(model.calls) == 1 and [r[1] for r in requests].count("/validate") == 1
    assert proposed(session)[0].text == FIXED
    assert (sink.counts.grounded, sink.counts.ungrounded) == (1, 0)  # one result per finding


def test_a_violating_replacement_is_rewritten_once():
    model = ScriptedModel(findings(replacement=BAD_REPLACEMENT), GOOD)
    outcome, session, sink, _ = run_review(model)
    assert outcome.status == DocassistStatus.DONE and len(model.calls) == 2 and "<draft>" in model.calls[1]
    change = proposed(session)[0]
    assert isinstance(change, ReplaceText) and change.text == FIXED
    assert sink.counts.ungrounded == 0


def test_a_violation_left_keeps_the_replacement_marked_ungrounded():
    bad = "<p>Rows are hidden with <code>isDeleted</code>.</p>"
    model = ScriptedModel(findings(replacement=BAD_REPLACEMENT), bad)
    outcome, session, sink, _ = run_review(model)
    assert outcome.status == DocassistStatus.DONE and len(model.calls) == 2
    assert "isDeleted" in proposed(session)[0].text
    assert sink.counts.reasons[VIOLATION_LEFT] == 1 and sink.counts.ungrounded == 1


def test_a_note_without_a_replacement_is_not_validated():
    model = ScriptedModel(findings())
    outcome, session, sink, requests = run_review(model)
    assert session.kinds() == ["note"] and [r[1] for r in requests].count("/validate") == 0
    assert sink.counts.grounded == 1


def test_mnemosyne_failing_does_not_block_the_review():
    def broken(server):
        server.fail_with = 503
    model = ScriptedModel(findings(replacement=BAD_REPLACEMENT))
    outcome, session, sink, _ = run_review(model, broken)
    assert outcome.status == DocassistStatus.DONE and session.kinds() == ["note", "propose"]
    assert "<knowledge>" not in model.calls[0] and len(model.calls) == 1
    assert proposed(session)[0].text == BAD_REPLACEMENT
    assert sink.counts.reasons[UNAVAILABLE] == 1 and sink.counts.ungrounded == 1


def test_mnemosyne_unreachable_does_not_block_the_review():
    model = ScriptedModel(findings(replacement=BAD_REPLACEMENT))
    outcome, session, sink, _ = run_review(model, url="http://127.0.0.1:1")
    assert outcome.status == DocassistStatus.DONE and session.kinds() == ["note", "propose"]
    assert sink.counts.reasons[UNAVAILABLE] >= 1
