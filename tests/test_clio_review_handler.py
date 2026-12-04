"""The Clio Review handler through the real session pipeline, with a fake session and a fake model."""

import asyncio
import json

import pytest

from app.schemas import collab_errors as errors
from app.schemas.clio import ClioRequest, DocassistStatus
from app.schemas.collab_doc_view import DocView
from app.schemas.collab_intents import Limits, Quote, Ready, ReplaceText
from app.services.clio_review_handler import ClioReviewHandler
from app.services.clio_session_pipeline import CollabClioPipeline
from app.services.clio_settings import ClioSettings, ModelPrice
from tests.test_clio_ask_handler import A, B, C, FakeAdapter, FakeConnector, FakeTitles, _block, _view

SETTINGS = ClioSettings(model="m1", retry_wait_seconds=0.01, prices={"m1": ModelPrice(3.0, 15.0)})


def request():
    return ClioRequest(requestId="req-1", docId="doc-1", projectId="p", kind="review", prompt="review",
                       agentId="agent-1", actedFor="user-1")


class FakeSession:
    def __init__(self, view, limits=None, note_errors=(), propose_errors=(), on_first_write=None):
        self.view, self.closed = view, False
        self.ready = Ready("s", "u", None, limits or Limits())
        self.calls = []
        self.note_errors, self.propose_errors = list(note_errors), list(propose_errors)
        self.on_first_write = on_first_write

    async def wait_for_update(self, after_seq=None, timeout=None):
        return self.view.seq

    async def next_event(self, timeout=None):
        await asyncio.Event().wait()

    async def note(self, read_set, block_id, text, quote=None, severity="info"):
        self.calls.append(("note", block_id, text, quote, severity))
        if self.on_first_write:
            change, self.on_first_write = self.on_first_write, None
            change(self.view)
        if self.note_errors:
            raise self.note_errors.pop(0)
        return "n"

    async def propose(self, read_set, changes, reason=None):
        self.calls.append(("propose", changes, reason))
        if self.propose_errors:
            raise self.propose_errors.pop(0)

    async def stop(self, reason):
        self.closed = True

    async def aclose(self):
        self.closed = True

    def kinds(self):
        return [c[0] for c in self.calls]


def doc():
    return _view(_block(A, "Overview", type_="heading"), _block(B, "The system is fast. Teh end."),
                 _block(C, "Second paragraph here."))


def finding(quote, category="unclear", message="msg", replacement=None):
    item = {"quote": quote, "category": category, "message": message}
    if replacement is not None:
        item["replacement"] = replacement
    return item


def run(session, findings, titles=None):
    adapter = FakeAdapter(deltas=(json.dumps({"findings": findings}),))
    handler = ClioReviewHandler(adapter, titles or FakeTitles())
    pipeline = CollabClioPipeline(FakeConnector(session), {"review": handler}, SETTINGS)
    return asyncio.run(pipeline.run(request())), adapter


def test_notes_and_replacements_with_severity_and_ranges():
    session = FakeSession(doc())
    outcome, adapter = run(session, [
        finding("Teh end", "wording", "typo", "The end"),
        finding("is fast", "inconsistency", "contradicts"),
        finding("Second paragraph", "missing", "m"),
    ])
    assert (outcome.status, outcome.reason) == (DocassistStatus.DONE, None)
    assert session.calls[0] == ("note", B, "typo", Quote(20, 27), "info")
    assert session.calls[1] == ("propose", [ReplaceText(B, 20, 27, "The end")], "typo")
    assert session.calls[2][4] == "warning" and session.calls[3][4] == "warning"
    assert "Overview\nThe system is fast. Teh end.\nSecond paragraph here." in adapter.messages[0]
    assert "My doc" in adapter.messages[0]
    assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (100, 50)


def test_dropped_quotes_and_nothing_to_report_are_done_without_writes():
    session = FakeSession(doc())
    outcome, _ = run(session, [finding("not in doc"), finding("fast. Teh"), finding("here.\nOverview")])
    assert outcome.status == DocassistStatus.DONE
    # "fast. Teh" is inside one block and is kept; the spanning and missing quotes are dropped
    assert session.kinds() == ["note"]
    session = FakeSession(doc())
    outcome, _ = run(session, [])
    assert outcome.status == DocassistStatus.DONE and session.calls == []


def test_stale_is_retried_once_with_the_quote_found_again():
    def shift(view):
        view.apply_snapshot({"seq": 2, "blocks": [_block(B, "Intro. The system is fast. Teh end.")]})

    session = FakeSession(doc(), note_errors=[errors.Stale()], on_first_write=shift)
    outcome, _ = run(session, [finding("Teh end")])
    assert outcome.status == DocassistStatus.DONE
    assert [c[3] for c in session.calls] == [Quote(20, 27), Quote(27, 34)]


def test_stale_whose_quote_is_gone_is_dropped():
    def edit(view):
        view.apply_snapshot({"seq": 2, "blocks": [_block(B, "Rewritten")]})

    session = FakeSession(doc(), note_errors=[errors.Stale()], on_first_write=edit)
    outcome, _ = run(session, [finding("Teh end")])
    assert outcome.status == DocassistStatus.DONE and session.kinds() == ["note"]


def test_conflict_on_the_replacement_keeps_the_note():
    session = FakeSession(doc(), propose_errors=[errors.Conflict()])
    outcome, _ = run(session, [finding("Teh end", "wording", "typo", "The end")])
    assert outcome.status == DocassistStatus.DONE
    assert session.kinds() == ["note", "propose"]


def test_a_refused_finding_drops_only_that_finding():
    session = FakeSession(doc(), note_errors=[errors.InvalidContent()])
    outcome, _ = run(session, [finding("Teh end"), finding("is fast")])
    assert outcome.status == DocassistStatus.DONE and session.kinds() == ["note", "note"]


def test_every_finding_refused_after_retry_fails_doc_busy():
    session = FakeSession(doc(), note_errors=[errors.Stale(), errors.Stale()])
    outcome, _ = run(session, [finding("Teh end")])
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "doc_busy")


def test_limits_cap_notes_and_suggestions():
    session = FakeSession(doc(), limits=Limits(max_open_notes=2, max_open_suggestions=1))
    outcome, _ = run(session, [finding("Teh end", message="a", replacement="x"),
                               finding("is fast", message="b", replacement="y"),
                               finding("Second", message="c", replacement="z")])
    assert outcome.status == DocassistStatus.DONE
    assert session.kinds() == ["note", "propose", "note"]


def test_a_reply_that_is_not_json_fails_with_model_error():
    adapter = FakeAdapter(deltas=("nonsense",))
    pipeline = CollabClioPipeline(FakeConnector(FakeSession(doc())),
                                  {"review": ClioReviewHandler(adapter, FakeTitles())}, SETTINGS)
    outcome = asyncio.run(pipeline.run(request()))
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "model_error")
