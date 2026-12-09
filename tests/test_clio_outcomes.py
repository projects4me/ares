"""Proactive outcomes to Mnemosyne's learn (Clio D-006): each outcome's payload, the kept text of an edit from the
settled blocks, the reason follow-up ignored, Mnemosyne down, and asked sessions sending nothing."""

import asyncio
import json
import logging

import httpx

from app.adapters.mnemosyne_client import MnemosyneClient
from app.schemas.clio import DocassistStatus
from app.schemas.collab_intents import SuggestionDecided
from app.schemas.knowledge import LearnStored, Unavailable
from app.services.clio_outcomes import ClioOutcomes
from app.services.clio_proactive_handler import ClioProactiveHandler, ProactiveLimits
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_writer import ProactiveWriter
from app.services.clio_gate import ClioGate
from app.services.clio_session_pipeline import CollabClioPipeline
from tests.test_clio_ask_handler import SETTINGS, FakeAdapter, FakeConnector, FakeTitles, _block
from tests.test_clio_proactive_handler import NOW, Session, doc, gate_reply, request

SUGGESTED = "Fields"  # what the fake writer's "<p>Fields</p>" says as plain text


class Sink:
    def __init__(self, answer=LearnStored(), fail=False):
        self.sent, self.answer, self.fail = [], answer, fail

    async def learn(self, payload, agent_id):
        self.sent.append((payload, agent_id))
        if self.fail:
            raise RuntimeError("secret suggestion text")
        return self.answer


class KeptSession(Session):
    """After the decision the suggestion's block ("blk") is in the doc with the text the person kept."""

    def __init__(self, view, decision, kept=None):
        super().__init__(view, decision)
        self.kept = kept

    def _decide(self, suggestion_id):
        if self.kept is not None:
            self.view.apply_changes({"seq": self.view.seq + 1, "blocks": [
                {"op": "insert", "blockId": "blk", "hash": "h-kept", "type": "paragraph", "text": self.kept,
                 "after": "bbbbbbbbbbbb"}]})
        super()._decide(suggestion_id)


def run_with(session, sink, timeout_clock=None):
    ledger = ProactiveLedger(clock=lambda: NOW)
    outcomes = ClioOutcomes(sink, settle_seconds=0, settle_max_seconds=0.2)
    handler = ClioProactiveHandler(ClioGate(FakeAdapter(deltas=(gate_reply(),))),
                                   ProactiveWriter(FakeAdapter(deltas=("<p>Fields</p>",))), ledger, FakeTitles(),
                                   limits=ProactiveLimits(3, 30), clock=timeout_clock or (lambda: NOW),
                                   outcomes=outcomes)
    pipeline = CollabClioPipeline(FakeConnector(session), {"proactive": handler}, SETTINGS)
    return asyncio.run(pipeline.run(request()))


def only(sink):
    assert len(sink.sent) == 1
    return sink.sent[0]


def test_accepted_sends_the_suggestion_as_kept():
    sink = Sink()
    outcome = run_with(Session(doc(), decision="accepted"), sink)
    payload, agent = only(sink)
    assert outcome.status == DocassistStatus.DONE and agent == "agent-1"
    assert payload == {"suggestionId": "sug-1", "projectId": "p", "docId": "doc-1", "mode": "proactive",
                       "outcome": "accepted", "grounded": False, "suggested": SUGGESTED, "kept": SUGGESTED}


def test_edited_sends_the_text_of_the_settled_blocks():
    sink = Sink()
    run_with(KeptSession(doc(), "edited", kept="Fields, edited"), sink)
    payload, _ = only(sink)
    assert payload["outcome"] == "edited" and payload["suggested"] == SUGGESTED
    assert payload["kept"] == "Fields, edited"


def test_an_edit_that_kept_the_text_is_sent_as_accepted():
    sink = Sink()
    run_with(KeptSession(doc(), "edited", kept=SUGGESTED), sink)
    payload, _ = only(sink)
    assert payload["outcome"] == "accepted" and payload["kept"] == SUGGESTED


def test_an_edit_whose_blocks_never_show_is_dropped():
    sink = Sink()
    outcome = run_with(Session(doc(), decision="edited"), sink)
    assert outcome.status == DocassistStatus.DONE and sink.sent == []


def test_rejected_sends_empty_kept():
    sink = Sink()
    run_with(Session(doc(), decision="rejected"), sink)
    payload, _ = only(sink)
    assert payload["outcome"] == "rejected" and payload["kept"] == "" and payload["suggested"] == SUGGESTED


def test_expiry_by_the_deadline_or_by_the_server_sends_expired():
    from datetime import timedelta
    sink = Sink()
    run_with(Session(doc()), sink, timeout_clock=lambda: NOW + timedelta(minutes=31))
    payload, _ = only(sink)
    assert payload["outcome"] == "expired" and payload["kept"] == ""
    sink = Sink()
    run_with(Session(doc(), decision="expired"), sink)
    assert only(sink)[0]["outcome"] == "expired"


def test_a_reason_follow_up_is_not_a_second_outcome():
    class ReasonSession(Session):
        def _decide(self, suggestion_id):
            self.events.put_nowait(SuggestionDecided(suggestion_id, "rejected", "me"))
            self.events.put_nowait(SuggestionDecided(suggestion_id, "rejected", "me", reason="too long"))
    sink = Sink()
    run_with(ReasonSession(doc()), sink)
    assert len(sink.sent) == 1


def test_a_broken_sink_or_refusal_never_affects_the_run_and_logs_no_text(caplog):
    caplog.set_level(logging.INFO)
    for sink in (Sink(fail=True), Sink(answer=Unavailable("http_503"))):
        outcome = run_with(Session(doc(), decision="accepted"), sink)
        assert outcome.status == DocassistStatus.DONE and len(sink.sent) == 1
    assert "secret suggestion text" not in caplog.text and SUGGESTED not in caplog.text.replace("Fields,", "")


def test_a_handler_without_outcomes_still_runs():
    ledger = ProactiveLedger(clock=lambda: NOW)
    handler = ClioProactiveHandler(ClioGate(FakeAdapter(deltas=(gate_reply(),))), ProactiveWriter(FakeAdapter()),
                                   ledger, FakeTitles(), limits=ProactiveLimits(3, 30), clock=lambda: NOW)
    pipeline = CollabClioPipeline(FakeConnector(Session(doc(), decision="accepted")), {"proactive": handler},
                                  SETTINGS)
    assert asyncio.run(pipeline.run(request())).status == DocassistStatus.DONE


def test_asked_sessions_send_nothing():
    import inspect
    from app.services import clio_ask_handler, clio_review_handler
    assert "learn" not in inspect.getsource(clio_ask_handler) + inspect.getsource(clio_review_handler)


# --- the gateway call

async def _learn(handler, payload=None):
    async def token(agent_id):
        return "tok"
    client = MnemosyneClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "http://m", token)
    try:
        return await client.learn(payload or {"suggestionId": "s"}, "agent-1")
    finally:
        await client.aclose()


def test_learn_202_stored_and_duplicate():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, json.loads(request.content), request.headers["Authorization"]))
        return httpx.Response(202, json={"suggestionId": "s", "status": "stored", "duplicate": len(seen) > 1})
    assert asyncio.run(_learn(handler)) == LearnStored(False)
    assert asyncio.run(_learn(handler)) == LearnStored(True)
    assert seen[0] == ("POST", "/learn", {"suggestionId": "s"}, "Bearer tok")


def test_learn_refusals_are_unavailable_by_status_only(caplog):
    caplog.set_level(logging.INFO)
    for status in (409, 400, 403, 413, 503):
        answer = asyncio.run(_learn(lambda r, s=status: httpx.Response(s, json={"error": {"code": "x"}}),
                                    {"suggested": "private words"}))
        assert answer == Unavailable(f"http_{status}")
    assert "private words" not in caplog.text


def test_learn_without_mnemosyne_is_unavailable():
    async def token(agent_id):
        return "tok"

    async def go():
        client = MnemosyneClient(httpx.AsyncClient(), "", token)
        try:
            return await client.learn({"a": 1}, "agent-1")
        finally:
            await client.aclose()
    assert asyncio.run(go()) == Unavailable("not_configured")
