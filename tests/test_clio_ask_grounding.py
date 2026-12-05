"""The Clio Ask handler grounded in Mnemosyne: fake Mnemosyne (loopback), fake model and fake session.
Rules in the prompt, the rewrite streamed into the same block, grounded and each ungrounded case, and
Mnemosyne being down never delaying or failing the answer."""

import asyncio
import time

import httpx

from app.adapters.base_ai_adapter import BaseAIAdapter, StreamResult
from app.adapters.mnemosyne_client import MnemosyneClient
from app.schemas.clio import ClioRequest, DocassistStatus
from app.schemas.collab_intents import LeaseEnded
from app.schemas.grounding import NOTHING_VISIBLE, UNAVAILABLE, VIOLATION_LEFT
from app.services import docs_prompts
from app.services.clio_ask_context import ContextLimits
from app.services.clio_ask_handler import ClioAskHandler
from app.services.clio_evidence_counter import CountingEvidenceSink
from app.services.clio_grounding import ClioGrounding
from app.services.clio_session_pipeline import CollabClioPipeline
from tests.fake_mnemosyne import FakeMnemosyne
from tests.test_clio_ask_handler import SETTINGS, FakeConnector, FakeSession, FakeTitles, doc

BAD = "<p>Rows are hidden with <code>isDeleted</code>.</p>"
GOOD = "<p>Rows are hidden with <code>deleted</code>.</p>"
HANG = None


async def token_source(agent_id):
    return "agent-token"


class ScriptedModel(BaseAIAdapter):
    """Answers call N with replies[N] (the last repeats); a HANG reply never finishes."""

    def __init__(self, *replies):
        self.replies, self.calls, self.systems = list(replies), [], []

    async def chat(self, message, **kwargs):
        raise NotImplementedError

    async def chat_stream(self, messages, **kwargs):
        self.calls.append(messages[0]["content"])
        self.systems.append(kwargs.get("system"))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if reply is HANG:
            await asyncio.Event().wait()
        for start in range(0, len(reply), 12):
            yield reply[start:start + 12]
        yield StreamResult(100, 50, "end_turn")

    def get_provider_name(self):
        return "fake"

    async def health_check(self):
        return {}

    async def authenticate(self):
        return {}


def request():
    return ClioRequest(requestId="req-1", docId="doc-1", projectId="p", kind="ask",
                       prompt="Describe how `Workspace` rows are deleted", agentId="agent-1", actedFor="user-7")


def run_ask(url, model, **kwargs):
    return asyncio.run(_ask(url, model, **kwargs))


def run_with_server(model, configure=None, **kwargs):
    holder = {}

    async def go():
        async with FakeMnemosyne() as server:
            if configure:
                configure(server)
            loop_result = await _ask(server.url, model, **kwargs)
            holder["requests"] = server.requests
            return loop_result
    outcome, session, sink = asyncio.run(go())
    return outcome, session, sink, holder["requests"]


async def _ask(url, model, session=None, timeout=1.0, body=None):
    session = session or FakeSession(doc())
    sink = CountingEvidenceSink()
    client = MnemosyneClient(httpx.AsyncClient(timeout=timeout), url, token_source, timeout)
    handler = ClioAskHandler(model, FakeTitles(), ContextLimits(2000, 500), ClioGrounding(client, model, sink))
    pipeline = CollabClioPipeline(FakeConnector(session), {"ask": handler}, SETTINGS)
    try:
        outcome = await (body(pipeline, session) if body else pipeline.run(request()))
        return outcome, session, sink
    finally:
        await client.aclose()


def updates(session):
    return [c[1] for c in session.calls if c[0] == "update"]


def text_of(nodes):
    return "".join(part["text"] for node in nodes for part in node["content"])


def test_the_rules_go_into_the_ask_prompt_and_a_clean_answer_is_grounded():
    model = ScriptedModel(GOOD)
    outcome, session, sink, requests = run_with_server(model)
    assert outcome.status == DocassistStatus.DONE
    assert "<knowledge>" in model.calls[0] and "soft_delete" in model.calls[0]
    assert docs_prompts.KNOWLEDGE_RULE in model.systems[0]
    assert len(model.calls) == 1 and session.kinds().count("start") == 1
    assert (sink.counts.grounded, sink.counts.ungrounded) == (1, 0)
    assert [r[1] for r in requests].count("/validate") == 1
    assert all(r[2].get("actedFor") == "user-7" for r in requests if r[1] == "/facts")


def test_without_grounding_the_prompt_has_no_knowledge():
    from tests.test_clio_ask_handler import FakeAdapter, run
    _, adapter = run(FakeSession(doc()))
    assert "<knowledge>" not in adapter.messages[0] and docs_prompts.KNOWLEDGE_RULE not in adapter.systems[0]


def test_a_violation_is_rewritten_into_the_same_block_before_the_stream_ends():
    model = ScriptedModel(BAD, GOOD)
    outcome, session, sink, _ = run_with_server(model)
    assert outcome.status == DocassistStatus.DONE
    assert session.kinds().count("start") == 1 and session.kinds()[-2:] == ["end", "stop"]
    shown = [text_of(u) for u in updates(session)]
    assert "isDeleted" in shown[-2] and shown[-1] == "Rows are hidden with deleted."
    assert text_of(session.calls[-2][1]) == "Rows are hidden with deleted."
    assert len(model.calls) == 2 and "<draft>" in model.calls[1]
    assert (sink.counts.grounded, sink.counts.ungrounded) == (1, 0)
    assert outcome.usage.input_tokens == 200


def test_the_selection_delete_follows_the_rewrite():
    model = ScriptedModel(BAD, GOOD)
    session = FakeSession(doc())

    async def body(pipeline, session):
        req = request().model_copy(update={"blockIds": ["aaaaaaaaaaaa"]})
        return await pipeline.run(req)

    _, session, _, _ = run_with_server(model, session=session, body=body)
    kinds = session.kinds()
    assert kinds.index("end") < kinds.index("propose")


def test_a_violation_left_after_the_rewrite_keeps_the_draft_and_is_ungrounded():
    model = ScriptedModel(BAD, BAD)
    outcome, session, sink, _ = run_with_server(model)
    assert outcome.status == DocassistStatus.DONE and len(model.calls) == 2
    assert "isDeleted" in text_of(session.calls[-2][1])
    assert sink.counts.reasons[VIOLATION_LEFT] == 1 and sink.counts.ungrounded == 1


def test_a_person_without_visible_repositories_gets_an_ungrounded_answer():
    def nobody(server):
        server.viewers = {}
    outcome, session, sink, _ = run_with_server(ScriptedModel(GOOD), nobody)
    assert outcome.status == DocassistStatus.DONE and "end" in session.kinds()
    assert sink.counts.reasons[NOTHING_VISIBLE] >= 1 and sink.counts.ungrounded == 1


def test_mnemosyne_failing_leaves_the_answer_written_and_ungrounded():
    def broken(server):
        server.fail_with = 503
    model = ScriptedModel(GOOD)
    outcome, session, sink, _ = run_with_server(model, broken)
    assert outcome.status == DocassistStatus.DONE and session.kinds()[-2:] == ["end", "stop"]
    assert "<knowledge>" not in model.calls[0] and len(model.calls) == 1
    assert sink.counts.reasons[UNAVAILABLE] == 1 and sink.counts.ungrounded == 1


def test_mnemosyne_unreachable_does_not_fail_the_answer():
    model = ScriptedModel(GOOD)
    outcome, session, sink = run_ask("http://127.0.0.1:1", model)
    assert outcome.status == DocassistStatus.DONE and "end" in session.kinds()
    assert sink.counts.reasons[UNAVAILABLE] == 1


def test_a_slow_mnemosyne_costs_no_more_than_the_gateway_timeout():
    def slow(server):
        server.delay = 5.0
    took = []

    async def body(pipeline, session):
        started = time.monotonic()
        outcome = await pipeline.run(request())
        took.append(time.monotonic() - started)
        return outcome

    outcome, session, sink, _ = run_with_server(ScriptedModel(GOOD), slow, timeout=0.2, body=body)
    assert outcome.status == DocassistStatus.DONE and "end" in session.kinds()
    assert took[0] < 2.0  # two gateway timeouts (facts, validate), not the server's 5 s
    assert sink.counts.reasons[UNAVAILABLE] >= 1


def test_a_lease_ended_during_the_rewrite_tries_the_whole_answer_once_more():
    model = ScriptedModel(BAD, HANG, GOOD)
    session = FakeSession(doc())

    async def body(pipeline, session):
        task = asyncio.create_task(pipeline.run(request()))
        await asyncio.sleep(0.3)
        session.events.put_nowait(LeaseEnded("lease-1", "edited"))
        return await task

    outcome, session, sink, _ = run_with_server(model, session=session, body=body)
    assert outcome.status == DocassistStatus.DONE
    assert session.starts == 2 and session.kinds().count("end") == 1
    assert text_of(session.calls[-2][1]) == "Rows are hidden with deleted."


def test_a_lease_ended_during_the_rewrite_twice_is_doc_busy():
    model = ScriptedModel(BAD, HANG, BAD, HANG)
    session = FakeSession(doc())

    async def body(pipeline, session):
        task = asyncio.create_task(pipeline.run(request()))
        await asyncio.sleep(0.3)
        session.events.put_nowait(LeaseEnded("lease-1", "edited"))
        await asyncio.sleep(0.3)
        session.events.put_nowait(LeaseEnded("lease-2", "edited"))
        return await task

    outcome, session, _, _ = run_with_server(model, session=session, body=body)
    assert (outcome.status, outcome.reason) == (DocassistStatus.FAILED, "doc_busy")
    assert "end" not in session.kinds()
