"""Clio's proactive run against the real collab server with people typing (the Hermes simulation harness in serve
mode, tests/collab_sim.py): ana types in a `mine` doc and pauses, Clio makes one proactive suggestion owned by her,
another writer cannot accept it, an undecided one expires, and an asked run behaves as before. Gate and writer are
fake streaming models; the outcome sink records what would go to Mnemosyne's learn.

Skipped unless COLLAB_SIM_DIR names the hermes `collab` folder and its harness lets a scenario set the doc's
`aiMode` (a proactive run is only allowed in `mine` or `everywhere`). No tokens or doc content are logged.
"""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import List

import pytest

from app.adapters.base_ai_adapter import StreamResult
from app.schemas.clio import ClioRequest, DocassistStatus
from app.schemas.knowledge import LearnStored
from app.services.clio_ask_context import ContextLimits
from app.services.clio_ask_handler import ClioAskHandler
from app.services.clio_gate import ClioGate
from app.services.clio_gate_check import GateCheck
from app.services.clio_outcomes import ClioOutcomes
from app.services.clio_proactive_handler import ClioProactiveHandler, ProactiveLimits
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_writer import ProactiveWriter
from app.services.clio_run_service import run_request
from app.services.clio_session_pipeline import CollabClioPipeline
from app.services.clio_settings import ClioSettings, ModelPrice
from tests.collab_sim import (AGENT_ID, ModelScript, ReportLog, SimConnector, SimServer, sim_dir, sim_supports,
                              skip_reason, until)

if sim_dir() is None:
    pytest.skip(skip_reason(), allow_module_level=True)
if not sim_supports("aiMode"):
    pytest.skip("the hermes sim:serve harness cannot set the doc's aiMode yet (scenario `aiMode`)",
                allow_module_level=True)

SETTINGS = ClioSettings(model="m1", retry_wait_seconds=1.0, prices={"m1": ModelPrice(3.0, 15.0)})
SEED = "Alpha one\nBeta two"
START = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
SUGGESTION = "<p>A suggested sentence.</p>"


def scenario(*steps: dict, end_ms: int = 60000) -> dict:
    """ana (and bo, who may write) connect; ana types the seed doc and pauses; then the steps."""
    return {"endAtMs": end_ms, "aiMode": "mine", "people": [{"name": "ana"}, {"name": "bo"}],
            "steps": [{"at": 0, "person": "ana", "do": "connect"}, {"at": 0, "person": "bo", "do": "connect"},
                      {"at": 150, "person": "ana", "do": "type", "text": SEED}] + list(steps)}


class SequenceModel(ModelScript):
    """The gate's reply on the first call, the writer's suggestion on the second."""

    def __init__(self, gate_reply):
        super().__init__([])
        self._replies = [lambda: [gate_reply()], lambda: [SUGGESTION]]

    async def chat_stream(self, messages, **kwargs):
        reply = self._replies[min(self.calls, 1)]()
        self.calls += 1
        for delta in reply:
            yield delta
            await asyncio.sleep(0.05)
        yield StreamResult(120, 60, "end_turn")


class RecordingSink:
    def __init__(self):
        self.payloads: List[dict] = []

    async def learn(self, payload, agent_id):
        self.payloads.append(payload)
        return LearnStored()


class Clock:
    """The ledger's and the handler's clock; `jump()` moves it past the suggestion's expiry."""

    def __init__(self):
        self.offset = timedelta()

    def __call__(self):
        return START + self.offset

    def jump(self, minutes: int):
        self.offset += timedelta(minutes=minutes)


async def proactive(steps: dict, expire: bool = False):
    """One proactive run for ana on the second block; returns (reports, final doc, learn payloads, ledger)."""
    clock, sink = Clock(), RecordingSink()
    async with SimServer(steps) as sim:
        request = ClioRequest(requestId=sim.request_id, docId=sim.doc_id, projectId="project-1", kind="proactive",
                              agentId=AGENT_ID, actedFor="ana", blockIds=[], blockHashes={})

        def select(view):
            block = view.blocks[1]
            request.blockHashes = {block.block_id: block.hash}
            return [block.block_id]

        connector = SimConnector(sim, seed=SEED, select=select, request=request)
        model = SequenceModel(lambda: json.dumps({
            "act": True, "action": "create", "targetBlockId": request.blockIds[0], "title": "Next",
            "intent": "Add a sentence.", "confidence": 0.9}))
        reports = ReportLog()
        ledger = ProactiveLedger(clock=clock)
        handler = ClioProactiveHandler(ClioGate(model, check=GateCheck()), ProactiveWriter(model), ledger,
                                       reports, limits=ProactiveLimits(3, 30), clock=clock,
                                       outcomes=ClioOutcomes(sink, settle_seconds=0.2, settle_max_seconds=1.0))
        pipeline = CollabClioPipeline(connector, {"proactive": handler}, SETTINGS)
        run = asyncio.ensure_future(run_request(pipeline, reports, request))
        try:
            await until(lambda: ledger.open_sections(sim.doc_id) != [], 20.0)
            if expire:
                clock.jump(31)
            await asyncio.wait_for(run, 60)
        finally:
            await connector.aclose()
        final = await sim.finish()
    return reports, final, sink.payloads, ledger


def agent_suggestions(final):
    return [s for s in final["suggestions"] if s.get("source") == "agent"]


def test_a_pause_gives_one_suggestion_owned_by_ana_and_her_accept_is_learned():
    reports, final, payloads, ledger = asyncio.run(proactive(scenario(
        {"at": 3000, "person": "ana", "do": "accept", "suggestion": 0})))
    (suggestion,) = agent_suggestions(final)
    assert suggestion["requestId"]
    assert reports.last.status == DocassistStatus.DONE
    assert [p["outcome"] for p in payloads] == ["accepted"] and payloads[0]["mode"] == "proactive"


def test_another_writer_cannot_accept_it_and_the_run_waits_for_ana():
    reports, final, payloads, ledger = asyncio.run(proactive(scenario(
        {"at": 3000, "person": "bo", "do": "accept", "suggestion": 0},
        {"at": 6000, "person": "ana", "do": "reject", "suggestion": 0})))
    assert [p["outcome"] for p in payloads] == ["rejected"], "bo's accept must not have decided it"


def test_an_undecided_suggestion_expires_and_is_learned_as_expired():
    reports, final, payloads, ledger = asyncio.run(proactive(scenario(), expire=True))
    assert reports.last.status == DocassistStatus.DONE
    assert [p["outcome"] for p in payloads] == ["expired"] and payloads[0]["kept"] == ""


def test_an_asked_run_behaves_as_before_next_to_the_proactive_handler():
    async def main():
        async with SimServer(scenario()) as sim:
            request = ClioRequest(requestId=sim.request_id, docId=sim.doc_id, projectId="project-1", kind="ask",
                                  prompt="secret prompt", agentId=AGENT_ID, actedFor="ana")
            connector = SimConnector(sim, seed=SEED, request=request)
            model = ModelScript(["<p>An ans", "wer</p>"])
            model.bind(connector)
            reports = ReportLog()
            handlers = {"ask": ClioAskHandler(model, reports, ContextLimits(2000, 500))}
            pipeline = CollabClioPipeline(connector, handlers, SETTINGS)
            try:
                await asyncio.wait_for(run_request(pipeline, reports, request), 60)
            finally:
                await connector.aclose()
            return reports, await sim.finish()
    reports, final = asyncio.run(main())
    assert [r.status for r in reports.reports] == [DocassistStatus.RUNNING, DocassistStatus.DONE]
    assert [b["text"] for b in final["blocks"]] == ["Alpha one", "Beta two"]
    assert len(agent_suggestions(final)) == 1
