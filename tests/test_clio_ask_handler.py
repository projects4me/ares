"""The Clio Ask handler through the real session pipeline, with a fake session and a fake streaming adapter."""

import asyncio

import pytest

from app.adapters.base_ai_adapter import BaseAIAdapter, StreamResult
from app.schemas import collab_errors as errors
from app.schemas.clio import ClioRequest, DocassistStatus
from app.schemas.collab_doc_view import DocView
from app.schemas.collab_intents import DeleteBlocks, LeaseEnded, StreamStarted, StreamUpdated, SuggestionDecided
from app.services.clio_ask_context import ContextLimits
from app.services.clio_ask_handler import ClioAskHandler
from app.services.clio_session_pipeline import CollabClioPipeline
from app.services.clio_settings import ClioSettings, ModelPrice

SETTINGS = ClioSettings(model="m1", retry_wait_seconds=0.01, prices={"m1": ModelPrice(3.0, 15.0)})
A, B, C = "aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"


def _block(block_id, text, parent=None, type_="paragraph", **attrs):
    return {"blockId": block_id, "hash": "h-" + block_id, "type": type_, "text": text, "parentId": parent,
            "node": {"type": type_, "attrs": attrs, "content": [{"type": "text", "text": text}]}}


def _view(*blocks):
    view = DocView()
    view.apply_snapshot({"seq": 1, "blocks": list(blocks)})
    return view


def request(block_ids=None):
    return ClioRequest(requestId="req-1", docId="doc-1", projectId="p", kind="ask", prompt="secret prompt",
                       agentId="agent-1", actedFor="user-1", blockIds=block_ids)


class FakeSession:
    def __init__(self, view, start_errors=(), propose_errors=()):
        self.view = view
        self.closed = False
        self.events = asyncio.Queue()
        self.calls = []
        self.start_errors = list(start_errors)
        self.propose_errors = list(propose_errors)
        self.starts = 0

    async def wait_for_update(self, after_seq=None, timeout=None):
        return self.view.seq

    async def next_event(self, timeout=None):
        return await self.events.get()

    async def stream_start(self, stream_id, read_set, after, reason=None):
        self.starts += 1
        self.calls.append(("start", [r.block_id for r in read_set], after))
        if self.start_errors:
            raise self.start_errors.pop(0)
        return StreamStarted(f"sug-{self.starts}", "blk", f"lease-{self.starts}")

    async def stream_update(self, stream_id, content):
        self.calls.append(("update", content))
        await asyncio.sleep(0)
        return StreamUpdated()

    async def stream_end(self, stream_id, content=None):
        self.calls.append(("end", content))
        return False

    async def stream_cancel(self, stream_id):
        self.calls.append(("cancel",))

    async def propose(self, read_set, changes, reason=None):
        self.calls.append(("propose", [r.block_id for r in read_set], changes, reason))
        if self.propose_errors:
            raise self.propose_errors.pop(0)

    async def stop(self, reason):
        self.calls.append(("stop", reason))
        self.closed = True

    async def aclose(self):
        self.closed = True

    def kinds(self):
        return [c[0] for c in self.calls]


class FakeConnector:
    def __init__(self, session):
        self.session = session

    async def open(self, doc_id, request_id, agent_id):
        return self.session


class FakeAdapter(BaseAIAdapter):
    """Yields its deltas, optionally pausing between them until `gate` is set, or hanging after them."""

    def __init__(self, deltas=("<p>Hel", "lo</p>"), gate=None, hang=False):
        self.deltas, self.gate, self.hang = deltas, gate, hang
        self.messages, self.systems, self.closed_early = [], [], False

    async def chat(self, message, **kwargs):
        raise NotImplementedError

    async def chat_stream(self, messages, **kwargs):
        self.messages.append(messages[0]["content"])
        self.systems.append(kwargs.get("system"))
        try:
            for index, delta in enumerate(self.deltas):
                if index and self.gate is not None:
                    await self.gate.wait()
                yield delta
            if self.hang:
                await asyncio.Event().wait()
            yield StreamResult(100, 50, "end_turn")
        except (asyncio.CancelledError, GeneratorExit):
            self.closed_early = True
            raise

    def get_provider_name(self):
        return "fake"

    async def health_check(self):
        return {}

    async def authenticate(self):
        return {}


class FakeTitles:
    def __init__(self, title="My doc", error=None):
        self.title, self.error, self.asked = title, error, []

    async def doc_title(self, doc_id, agent_id):
        self.asked.append((doc_id, agent_id))
        if self.error:
            raise self.error
        return self.title


def run(session, adapter=None, block_ids=None, titles=None, limits=None, body=None):
    adapter = adapter or FakeAdapter()
    handler = ClioAskHandler(adapter, titles or FakeTitles(), limits or ContextLimits(2000, 500))
    pipeline = CollabClioPipeline(FakeConnector(session), {"ask": handler}, SETTINGS)

    async def go():
        if body:
            return await body(pipeline, session)
        return await pipeline.run(request(block_ids))

    return asyncio.run(go()), adapter


def doc():
    return _view(_block(A, "First"), _block(B, "Second"), _block(C, "Third"))


def test_without_a_selection_the_answer_goes_after_the_last_block_and_nothing_is_deleted():
    session = FakeSession(doc())
    outcome, adapter = run(session)
    assert (outcome.status, outcome.reason) == (DocassistStatus.DONE, None)
    assert session.calls[0] == ("start", [C], C)
    assert session.kinds() == ["start", "update", "update", "end", "stop"]
    assert "<selection>\n\n</selection>" in adapter.messages[0]
    assert "First\nSecond\nThird" in adapter.messages[0] and "secret prompt" in adapter.messages[0]
    assert session.calls[-1] == ("stop", "done")


def test_node_updates_arrive_in_order_and_grow():
    session = FakeSession(doc())
    run(session)
    updates = [c[1] for c in session.calls if c[0] == "update"]
    assert updates[0][0]["content"][0]["text"] == "Hel" and updates[1][0]["content"][0]["text"] == "Hello"
    assert session.calls[-2][1] == updates[-1]


def test_with_a_selection_it_streams_after_the_last_selected_block_then_proposes_the_delete():
    session = FakeSession(doc())
    outcome, adapter = run(session, block_ids=[B, A])
    assert outcome.status == DocassistStatus.DONE
    assert session.calls[0] == ("start", [A, B], B)
    propose = [c for c in session.calls if c[0] == "propose"][0]
    assert propose[1] == [A, B] and propose[2] == [DeleteBlocks([A, B])] and propose[3] == "Replaced by the answer above"
    assert session.kinds().index("end") < session.kinds().index("propose")
    assert "<selection>\n<p>First</p><p>Second</p>\n</selection>" in adapter.messages[0]
    assert "Third" in adapter.messages[0] and adapter.systems[0]


def test_usage_is_reported():
    outcome, _ = run(FakeSession(doc()))
    assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (100, 50)
    assert outcome.usage.cost_usd == pytest.approx((100 * 3 + 50 * 15) / 1_000_000)


def test_the_selection_is_not_deleted_when_it_is_not_consecutive():
    session = FakeSession(doc())
    outcome, _ = run(session, block_ids=[A, C])
    assert outcome.status == DocassistStatus.DONE
    assert "propose" not in session.kinds() and "end" in session.kinds()


def test_the_selection_is_not_deleted_across_parents():
    view = _view(_block(A, "First"), _block(B, "Second"), _block(C, "Inner", parent=B))
    session = FakeSession(view)
    run(session, block_ids=[A, C])
    assert "propose" not in session.kinds()


def test_an_empty_answer_cancels_the_stream_and_deletes_nothing():
    session = FakeSession(doc())
    outcome, _ = run(session, FakeAdapter(deltas=("  ",)), block_ids=[A])
    assert outcome.status == DocassistStatus.DONE
    assert session.kinds() == ["start", "cancel", "stop"]


def test_a_selected_block_that_is_gone_fails_without_streaming():
    session = FakeSession(doc())
    outcome, _ = run(session, block_ids=["zzzzzzzzzzzz"])
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "selection_gone")
    assert session.calls == [("stop", "failed")]


def test_stale_at_start_retries_once_from_the_fresh_view():
    session = FakeSession(doc(), start_errors=[errors.Stale("x")])
    outcome, _ = run(session)
    assert outcome.status == DocassistStatus.DONE and session.starts == 2


def test_stale_twice_at_start_is_doc_busy():
    session = FakeSession(doc(), start_errors=[errors.Stale("x"), errors.Conflict("y")])
    outcome, _ = run(session)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "doc_busy")


def test_a_conflict_on_the_delete_retries_once():
    session = FakeSession(doc(), propose_errors=[errors.Conflict("x")])
    outcome, _ = run(session, block_ids=[A])
    assert outcome.status == DocassistStatus.DONE and session.kinds().count("propose") == 2


def test_a_conflict_twice_on_the_delete_is_doc_busy():
    session = FakeSession(doc(), propose_errors=[errors.Conflict("x"), errors.Stale("y")])
    outcome, _ = run(session, block_ids=[A])
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "doc_busy")


def test_rejecting_the_block_stops_the_model_and_is_done():
    session = FakeSession(doc())
    adapter = FakeAdapter(hang=True)

    async def body(pipeline, session):
        task = asyncio.create_task(pipeline.run(request([A])))
        await asyncio.sleep(0.05)
        session.events.put_nowait(SuggestionDecided("sug-1", "rejected", "user-1"))
        return await task

    outcome, _ = run(session, adapter, body=body)
    assert outcome.status == DocassistStatus.DONE
    assert adapter.closed_early and "end" not in session.kinds() and "propose" not in session.kinds()
    assert "cancel" in session.kinds()


def test_another_suggestion_decided_does_not_stop_the_answer():
    session = FakeSession(doc())
    session.events.put_nowait(SuggestionDecided("other", "rejected", "user-1"))
    outcome, _ = run(session)
    assert outcome.status == DocassistStatus.DONE and "end" in session.kinds()


def test_lease_ended_stops_the_model_and_retries_the_whole_answer_once():
    session = FakeSession(doc())
    adapters = []

    class Adapter(FakeAdapter):
        async def chat_stream(self, messages, **kwargs):
            adapters.append(self)
            self.hang = len(adapters) == 1  # only the first answer is left hanging
            async for item in super().chat_stream(messages, **kwargs):
                yield item

    adapter = Adapter()

    async def body(pipeline, session):
        task = asyncio.create_task(pipeline.run(request()))
        await asyncio.sleep(0.05)
        session.events.put_nowait(LeaseEnded("lease-1", "edited", "s"))
        return await task

    outcome, _ = run(session, adapter, body=body)
    assert outcome.status == DocassistStatus.DONE and session.starts == 2
    assert session.kinds().count("end") == 1 and len(adapters) == 2


def test_lease_ended_twice_gives_up_doc_busy():
    session = FakeSession(doc())
    adapter = FakeAdapter(hang=True)

    async def body(pipeline, session):
        task = asyncio.create_task(pipeline.run(request()))
        for lease in ("lease-1", "lease-2"):
            await asyncio.sleep(0.05)
            session.events.put_nowait(LeaseEnded(lease, "deleted", "s"))
        return await task

    outcome, _ = run(session, adapter, body=body)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "doc_busy")
    assert session.starts == 2 and "end" not in session.kinds()
    assert outcome.usage.input_tokens == 0


def test_a_cancelled_run_stops_the_model_cancels_the_stream_and_is_stopped():
    session = FakeSession(doc())
    adapter = FakeAdapter(hang=True)

    async def body(pipeline, session):
        task = asyncio.create_task(pipeline.run(request()))
        await asyncio.sleep(0.05)
        task.cancel()
        return await task

    outcome, _ = run(session, adapter, body=body)
    assert (outcome.status, outcome.reason) == (DocassistStatus.STOPPED, "cancelled")
    assert adapter.closed_early and "cancel" in session.kinds()
    assert session.calls[-1] == ("stop", "cancelled")


def test_a_model_failure_cancels_the_stream_and_fails_with_model_error():
    class Broken(FakeAdapter):
        async def chat_stream(self, messages, **kwargs):
            yield "<p>x"
            raise RuntimeError("provider said: secret prompt")

    session = FakeSession(doc())
    outcome, _ = run(session, Broken())
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "model_error")
    assert "cancel" in session.kinds()


def test_the_title_is_read_with_the_agent_and_an_empty_one_is_used_when_refused():
    titles = FakeTitles("Plan")
    _, adapter = run(FakeSession(doc()), titles=titles)
    assert titles.asked == [("doc-1", "agent-1")] and "<title>\nPlan\n</title>" in adapter.messages[0]
    _, adapter = run(FakeSession(doc()), titles=FakeTitles(error=RuntimeError("403")))
    assert "<title>\n\n</title>" in adapter.messages[0]


def test_the_text_around_the_selection_is_capped():
    view = _view(_block(A, "x" * 50), _block(B, "mid"), _block(C, "y" * 50))
    _, adapter = run(FakeSession(view), block_ids=[B], limits=ContextLimits(10, 5))
    assert "<before>\n" + "x" * 10 + "\n</before>" in adapter.messages[0]
    assert "<after>\n" + "y" * 5 + "\n</after>" in adapter.messages[0]


def test_a_code_fence_around_the_answer_is_stripped():
    session = FakeSession(doc())
    run(session, FakeAdapter(deltas=("```html\n<p>Hi</p>", "\n```")))
    nodes = session.calls[-2][1]
    assert nodes[0]["content"][0]["text"] == "Hi"


def test_the_prompt_and_the_answer_are_never_logged(caplog):
    caplog.set_level("DEBUG")
    run(FakeSession(doc(), start_errors=[errors.Stale("x")]), block_ids=[A])
    assert "secret prompt" not in caplog.text and "Hello" not in caplog.text and "Second" not in caplog.text
