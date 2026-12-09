"""The proactive run handler through the real session pipeline, with a fake session, fake models, a fake Mnemosyne
and the real ledger."""

import asyncio
import json
from datetime import datetime, timedelta, timezone

from app.schemas import collab_errors as errors
from app.schemas.clio import ClioRequest, DocassistStatus
from app.schemas.clio_gate import ACTION_CREATE, ACTION_REVISE
from app.schemas.collab_intents import Proposed, Quote, ReplaceBlocks, SuggestionDecided
from app.schemas.knowledge import Position, ValidateResult, Violation
from app.services.clio_conflict_notes import ConflictNote
from app.services.clio_gate import ClioGate
from app.services.clio_gate_check import GateCheck
from app.services.clio_proactive_handler import ClioProactiveHandler, ProactiveLimits
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_writer import ProactiveWriter
from app.services.clio_session_pipeline import CollabClioPipeline
from tests.test_clio_ask_handler import SETTINGS, FakeAdapter, FakeConnector, FakeSession, FakeTitles, _block, _view

A, B, C = "aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"
NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
VIOLATION = Violation("isDeleted", Position(0, 1, 1), "field-name", "field", "deleted", "Soft delete flag.",
                      "c1", 9, 10)


def gate_reply(action=ACTION_CREATE, target=B, title="Fields", confidence=0.9):
    return json.dumps({"act": True, "action": action, "targetBlockId": target, "title": title,
                       "intent": "List the fields.", "confidence": confidence})


def request(hashes=None):
    return ClioRequest(requestId="row-1", docId="doc-1", projectId="p", kind="proactive", agentId="agent-1",
                       actedFor="me", blockIds=[B], blockHashes=hashes if hashes is not None else {B: "h-" + B})


class Session(FakeSession):
    """Adds notes and proposals, and the person's decision once a suggestion is left in the doc."""

    def __init__(self, view, decision=None, note_errors=()):
        super().__init__(view)
        self.decision = decision
        self.note_errors = list(note_errors)

    def _decide(self, suggestion_id):
        if self.decision:
            self.events.put_nowait(SuggestionDecided(suggestion_id, self.decision, "me"))

    async def stream_end(self, stream_id, content=None):
        await super().stream_end(stream_id, content)
        self._decide(f"sug-{self.starts}")
        return False

    async def propose(self, read_set, changes, reason=None):
        await super().propose(read_set, changes, reason)
        self._decide("sug-replace")
        return Proposed(["sug-replace"], [B])

    async def note(self, read_set, block_id, text, quote=None, severity="info"):
        self.calls.append(("note", [r.block_id for r in read_set], block_id, text, quote, severity))
        if self.note_errors:
            raise self.note_errors.pop(0)
        return "n_1"


class FakeConflicts:
    def __init__(self, notes=()):
        self._notes = list(notes)
        self.asked = []

    async def notes(self, doc_id, blocks, acted_for, agent_id, repository=None):
        self.asked.append((doc_id, [b.block_id for b in blocks], acted_for, agent_id))
        return self._notes


class FakeKnowledge:
    def __init__(self):
        self.validated = []

    async def validate(self, draft, acted_for, agent_id, subject=None, repository=None):
        self.validated.append(draft)
        return ValidateResult(None, "ok", False, [VIOLATION], [], False)


def doc():
    return _view(_block(A, "Intro"), _block(B, "The issue model has a deleted flag."), _block(C, "Outro"))


def run(session, reply=None, ledger=None, conflicts=None, limits=None, clock=lambda: NOW, hashes=None,
        writer_deltas=("<p>Fie", "lds</p>"), gate_check=None):
    gate_model = FakeAdapter(deltas=(reply if reply is not None else gate_reply(),))
    writer_model = FakeAdapter(deltas=writer_deltas)
    ledger = ledger or ProactiveLedger(clock=lambda: NOW)
    knowledge = FakeKnowledge()
    handler = ClioProactiveHandler(ClioGate(gate_model, check=gate_check or GateCheck()),
                                   ProactiveWriter(writer_model), ledger, FakeTitles(),
                                   conflicts=conflicts or FakeConflicts(), knowledge=knowledge,
                                   limits=limits or ProactiveLimits(3, 30), clock=clock)
    pipeline = CollabClioPipeline(FakeConnector(session), {"proactive": handler}, SETTINGS)
    outcome = asyncio.run(pipeline.run(request(hashes)))
    return outcome, gate_model, writer_model, ledger, knowledge


def test_a_gate_decline_closes_the_row_with_no_suggestion_and_its_usage():
    session = Session(doc())
    outcome, gate_model, writer_model, ledger, knowledge = run(session, reply='{"act": false}')
    assert (outcome.status, outcome.reason) == (DocassistStatus.DONE, None)
    assert outcome.usage.input_tokens == 100  # the gate's call
    assert session.kinds() == ["stop"] and writer_model.messages == []
    # The gate saw the target, its neighbours and Mnemosyne's violation of what is written.
    assert f"[block {B}]" in gate_model.messages[0] and "Intro" in gate_model.messages[0]
    assert "isDeleted" in gate_model.messages[0] and knowledge.validated == ["The issue model has a deleted flag."]


def test_a_conflict_gives_a_note_and_no_gate_or_writer():
    session = Session(doc())
    note = ConflictNote(B, 4, 15, "This disagrees with its sources.")
    conflicts = FakeConflicts([note])
    outcome, gate_model, writer_model, _, _ = run(session, conflicts=conflicts)
    assert outcome.status == DocassistStatus.DONE
    assert conflicts.asked == [("doc-1", [B], "me", "agent-1")]
    assert session.calls[0] == ("note", [B], B, "This disagrees with its sources.", Quote(4, 15), "warning")
    assert gate_model.messages == [] and writer_model.messages == []


def test_a_create_streams_after_the_target_is_registered_and_held_until_decided():
    session = Session(doc(), decision="accepted")
    ledger = ProactiveLedger(clock=lambda: NOW)
    outcome, _, writer_model, ledger, _ = run(session, ledger=ledger)
    assert outcome.status == DocassistStatus.DONE
    assert session.calls[0] == ("start", [B], B)
    assert session.kinds() == ["start", "update", "update", "end", "stop"]
    assert outcome.usage.input_tokens == 200  # the gate's and the writer's calls
    assert "<action>\ncreate\n</action>" in writer_model.messages[0]
    assert "<section>\nFields\n</section>" in writer_model.messages[0]
    # Decided: the slot is free again.
    assert ledger.has_room("doc-1", "me", 1) and ledger.open_sections("doc-1") == []


def test_the_suggestion_waits_in_the_ledger_until_it_is_decided():
    async def scenario():
        session = Session(doc())
        ledger = ProactiveLedger(clock=lambda: NOW)
        handler = ClioProactiveHandler(ClioGate(FakeAdapter(deltas=(gate_reply(),))),
                                       ProactiveWriter(FakeAdapter()), ledger, FakeTitles(),
                                       limits=ProactiveLimits(3, 30), clock=lambda: NOW)
        pipeline = CollabClioPipeline(FakeConnector(session), {"proactive": handler}, SETTINGS)
        running = asyncio.create_task(pipeline.run(request()))
        while "end" not in session.kinds():
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.01)
        held = (running.done(), ledger.open_sections("doc-1"))
        session.events.put_nowait(SuggestionDecided("sug-1", "rejected", "me"))
        outcome = await running
        return held, outcome, ledger

    (done, open_sections), outcome, ledger = asyncio.run(scenario())
    assert not done and open_sections == [("Fields", B)]
    assert outcome.status == DocassistStatus.DONE
    assert ledger.open_sections("doc-1") == [] and ledger.rejected_sections("doc-1") == [("Fields", B)]


def test_expiry_frees_the_slot_and_stops_the_session_so_collab_expires_it():
    session = Session(doc())
    outcome, _, _, ledger, _ = run(session, clock=lambda: NOW + timedelta(minutes=31))
    assert outcome.status == DocassistStatus.DONE
    assert session.calls[-1] == ("stop", "done")
    assert ledger.open_sections("doc-1") == [] and ledger.rejected_sections("doc-1") == []


def test_a_revise_streams_a_preview_then_proposes_one_replacement_of_the_target():
    session = Session(doc(), decision="accepted")
    outcome, _, _, _, _ = run(session, reply=gate_reply(ACTION_REVISE))
    assert outcome.status == DocassistStatus.DONE
    assert session.kinds() == ["start", "update", "update", "cancel", "propose", "stop"]
    propose = [c for c in session.calls if c[0] == "propose"][0]
    assert propose[1] == [B] and isinstance(propose[2][0], ReplaceBlocks) and propose[2][0].block_ids == [B]
    assert propose[3] == "Fields"


def test_a_changed_target_ends_the_run_with_no_model_call():
    session = Session(doc())
    outcome, gate_model, writer_model, _, _ = run(session, hashes={B: "h-older"})
    assert outcome.status == DocassistStatus.DONE
    assert gate_model.messages == [] and writer_model.messages == [] and session.kinds() == ["stop"]


def test_a_target_gone_from_the_snapshot_ends_the_run():
    session = Session(_view(_block(A, "Intro")))
    outcome, gate_model, _, _, _ = run(session)
    assert outcome.status == DocassistStatus.DONE and gate_model.messages == []


def test_no_room_for_the_person_means_no_gate_call():
    ledger = ProactiveLedger(clock=lambda: NOW)
    ledger.add("doc-1", "me", "s_other", 30, "Other", A)
    outcome, gate_model, _, _, _ = run(Session(doc()), ledger=ledger, limits=ProactiveLimits(1, 30))
    assert outcome.status == DocassistStatus.DONE and gate_model.messages == []


def test_pending_and_rejected_sections_go_to_the_gate():
    ledger = ProactiveLedger(clock=lambda: NOW)
    ledger.add("doc-1", "someone", "s_other", 30, "Access", A)
    ledger.reject_title("doc-1", "Fields", B)
    outcome, gate_model, writer_model, _, _ = run(Session(doc()), ledger=ledger)
    assert "- Access" in gate_model.messages[0] and "- Fields" in gate_model.messages[0]
    # The check refuses the rejected section, so nothing is written.
    assert outcome.status == DocassistStatus.DONE and writer_model.messages == []


def test_a_rejection_while_streaming_stops_the_writer_and_records_the_section():
    async def scenario():
        gate = asyncio.Event()
        session = Session(doc())
        ledger = ProactiveLedger(clock=lambda: NOW)
        writer_model = FakeAdapter(gate=gate)
        handler = ClioProactiveHandler(ClioGate(FakeAdapter(deltas=(gate_reply(),))), ProactiveWriter(writer_model),
                                       ledger, FakeTitles(), limits=ProactiveLimits(3, 30), clock=lambda: NOW)
        pipeline = CollabClioPipeline(FakeConnector(session), {"proactive": handler}, SETTINGS)
        running = asyncio.create_task(pipeline.run(request()))
        while "update" not in session.kinds():
            await asyncio.sleep(0.001)
        session.events.put_nowait(SuggestionDecided("sug-1", "rejected", "me"))
        outcome = await running
        return outcome, session, ledger, writer_model

    outcome, session, ledger, writer_model = asyncio.run(scenario())
    assert outcome.status == DocassistStatus.DONE
    assert "cancel" in session.kinds() and "end" not in session.kinds() and writer_model.closed_early
    assert ledger.rejected_sections("doc-1") == [("Fields", B)] and ledger.open_sections("doc-1") == []


class StaleUpdateSession(Session):
    async def stream_update(self, stream_id, content):
        await super().stream_update(stream_id, content)
        raise errors.Stale("the block changed")


def test_the_doc_moving_under_the_stream_takes_it_out_and_ends_done():
    session = StaleUpdateSession(doc())
    outcome, _, _, ledger, _ = run(session)
    assert (outcome.status, outcome.reason) == (DocassistStatus.DONE, None)
    assert "cancel" in session.kinds() and "end" not in session.kinds()
    assert ledger.has_room("doc-1", "me", 1)


class DeliveredDecisionSession(Session):
    """The decision reaches the handler's queue before the stream_end answer does."""

    async def stream_end(self, stream_id, content=None):
        result = await super().stream_end(stream_id, content)
        await asyncio.sleep(0.01)
        return result


def test_a_rejection_already_queued_at_the_deadline_is_still_recorded():
    session = DeliveredDecisionSession(doc(), decision="rejected")
    outcome, _, _, ledger, _ = run(session, clock=lambda: NOW + timedelta(minutes=31))
    assert outcome.status == DocassistStatus.DONE
    assert ledger.rejected_sections("doc-1") == [("Fields", B)]


def test_the_persons_slot_is_held_while_the_gate_works():
    ledger = ProactiveLedger(clock=lambda: NOW)
    seen = []

    class WatchingCheck(GateCheck):
        def check(self, reply, gate_input):
            seen.append(ledger.has_room("doc-1", "me", 1))
            return super().check(reply, gate_input)

    run(Session(doc()), reply='{"act": false}', ledger=ledger, gate_check=WatchingCheck())
    assert seen == [False] and ledger.has_room("doc-1", "me", 1)
