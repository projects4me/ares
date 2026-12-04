"""
Clio against the real collab server with people typing while it works: the Hermes simulation harness in serve
mode (tests/collab_sim.py) serves the collab server on a loopback port, Clio's Ask and Review run for real
against it with a fake streaming model and a fake Docassist reporter. Skipped unless COLLAB_SIM_DIR names the
hermes `collab` folder (see the README). No live model calls; no tokens, prompts or doc content are logged.

Where a scenario needs the server to refuse a write as `stale`, the session's view lags (LaggingSession): the
person's edit is in the doc, the agent has not seen it yet, and the real server refuses the write.
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import pytest

from app.schemas.clio import ClioRequest, DocassistStatus
from app.services.clio_ask_context import ContextLimits
from app.services.clio_ask_handler import ClioAskHandler
from app.services.clio_review_handler import ClioReviewHandler
from app.services.clio_run_service import run_request
from app.services.clio_session_pipeline import CollabClioPipeline
from app.services.clio_settings import ClioSettings, ModelPrice
from tests.collab_sim import AGENT_ID, ModelScript, ReportLog, SimConnector, SimServer, doc_text, sim_dir, skip_reason

if sim_dir() is None:
    pytest.skip(skip_reason(), allow_module_level=True)

SETTINGS = ClioSettings(model="m1", retry_wait_seconds=1.0, prices={"m1": ModelPrice(3.0, 15.0)})
SEED = "Alpha one\nBeta two\nGamma three"
ALPHA, BETA, GAMMA = range(3)
# Offsets into the doc's text (paragraphs joined by one newline): the ends of Alpha one, Beta two, Gamma three.
END_ALPHA, END_BETA, END_GAMMA = 9, 18, 30
RUNNING, DONE, FAILED, STOPPED = (DocassistStatus.RUNNING, DocassistStatus.DONE, DocassistStatus.FAILED,
                                  DocassistStatus.STOPPED)


def scenario(*steps: dict, end_ms: int = 60000, seeded: bool = True) -> dict:
    """ana connects and types the seed doc, then the steps; the run stays open until the test ends it."""
    seed = [{"at": 0, "person": "ana", "do": "connect"}, {"at": 150, "person": "ana", "do": "type", "text": SEED}]
    return {"endAtMs": end_ms, "people": [{"name": "ana"}], "steps": (seed if seeded else []) + list(steps)}


@dataclass
class Result:
    reports: ReportLog
    final: Dict
    connector: SimConnector
    model: ModelScript

    @property
    def last(self):
        return self.reports.last

    @property
    def statuses(self) -> List[DocassistStatus]:
        return [r.status for r in self.reports.reports]

    @property
    def texts(self) -> List[str]:
        return [block["text"] for block in self.final["blocks"]]

    @property
    def agent_suggestions(self) -> List[dict]:
        return [s for s in self.final["suggestions"] if s.get("source") == "agent"]


def pick(*positions: int) -> Callable:
    """Selects the blocks at these positions of the doc as it is when the session opens."""
    return lambda view: [view.blocks[i].block_id for i in positions]


async def simulate(kind: str, steps: dict, model: ModelScript, select: Optional[Callable] = None,
                   seed: Optional[str] = SEED, retry_no_writer: bool = True, lag_waits: int = 0,
                   title_gate: Optional[Callable[[SimConnector], Callable]] = None) -> Result:
    async with SimServer(steps) as sim:
        request = ClioRequest(requestId=sim.request_id, docId=sim.doc_id, projectId="project-1", kind=kind,
                              prompt="secret prompt", agentId=AGENT_ID, actedFor="ana")
        connector = SimConnector(sim, seed=seed, retry_no_writer=retry_no_writer, select=select, request=request,
                                 lag_waits=lag_waits)
        model.bind(connector)
        reports = ReportLog(title_gate(connector) if title_gate else None)
        handlers = {"ask": ClioAskHandler(model, reports, ContextLimits(2000, 500)),
                    "review": ClioReviewHandler(model, reports)}
        pipeline = CollabClioPipeline(connector, handlers, SETTINGS)
        try:
            await asyncio.wait_for(run_request(pipeline, reports, request), 60)
        finally:
            await connector.aclose()
        final = await sim.finish()
    return Result(reports, final, connector, model)


def run(*args, **kwargs) -> Result:
    return asyncio.run(simulate(*args, **kwargs))


def shows(text: str) -> Callable[[SimConnector], Callable[[], bool]]:
    """A gate that opens once the agent's live view of the doc holds text."""
    return lambda c: lambda: c.live is not None and text in doc_text(c.live.view)


def hides(text: str) -> Callable[[SimConnector], Callable[[], bool]]:
    return lambda c: lambda: c.live is not None and text not in doc_text(c.live.view)


def never(c: SimConnector) -> Callable[[], bool]:
    return lambda: False


def findings(*items: dict) -> str:
    return json.dumps({"findings": list(items)})


def finding(quote: str, message: str, replacement: Optional[str] = None) -> dict:
    return {"quote": quote, "category": "wording", "message": message, "replacement": replacement}


def assert_done_with_usage(result: Result, input_tokens: int = 120, output_tokens: int = 60) -> None:
    assert result.statuses == [RUNNING, DONE]
    assert result.last.reason is None
    assert (result.last.usage.input_tokens, result.last.usage.output_tokens) == (input_tokens, output_tokens)
    assert result.last.usage.cost_usd == pytest.approx((input_tokens * 3 + output_tokens * 15) / 1_000_000)


# --- Ask -------------------------------------------------------------------------------------------------------


def test_ask_while_a_person_types_in_another_block_streams_the_answer_and_leaves_the_edit_alone():
    result = run("ask", scenario({"at": 1500, "person": "ana", "do": "type", "text": "!", "offset": END_ALPHA}),
                 ModelScript(["<p>An ans", "wer</p>"], gates={1: shows("Alpha one!")}))
    assert_done_with_usage(result)
    assert result.texts == ["Alpha one!", "Beta two", "Gamma three"]
    (suggestion,) = result.agent_suggestions
    assert (suggestion["kind"], suggestion["streaming"], suggestion["requestId"]) == ("proposedBlock", False, "req-sim")
    assert result.model.calls == 1 and result.model.finished


def test_ask_while_a_person_types_in_the_anchor_block_the_stream_survives_the_edits_under_the_lease_count():
    # Four edits of the anchor block (Gamma three): one under the lease's five, so the stream is not cut off.
    typing = [{"at": 1500 + 200 * i, "person": "ana", "do": "type", "text": "x", "offset": END_GAMMA + i}
              for i in range(4)]
    result = run("ask", scenario(*typing), ModelScript(["<p>An ans", "wer</p>"], gates={1: shows("Gamma threexxxx")}))
    assert_done_with_usage(result)
    assert result.texts[-1] == "Gamma threexxxx"
    (suggestion,) = result.agent_suggestions
    assert suggestion["streaming"] is False
    assert result.model.calls == 1


def test_ask_with_a_selection_streams_the_answer_and_proposes_deleting_the_selection():
    result = run("ask", scenario({"at": 1500, "person": "ana", "do": "type", "text": "!", "offset": END_ALPHA}),
                 ModelScript(["<p>Short", "er</p>"], gates={1: shows("Alpha one!")}), select=pick(BETA))
    assert_done_with_usage(result)
    assert result.texts == ["Alpha one!", "Beta two", "Gamma three"]
    answer, deletion = result.agent_suggestions
    assert answer["streaming"] is False
    assert deletion["kind"] == "proposedBlock" and deletion["blockIds"]
    assert {s["requestId"] for s in result.agent_suggestions} == {"req-sim"}


def test_ask_when_a_person_deletes_the_anchor_at_the_start_the_write_is_retried_once_and_lands():
    result = run("ask", scenario({"at": 1000, "person": "ana", "do": "deleteBlock", "block": GAMMA}),
                 ModelScript(["<p>An ans", "wer</p>"]), lag_waits=1, title_gate=hides("Gamma three"))
    assert_done_with_usage(result)
    assert result.texts == ["Alpha one", "Beta two"]
    (suggestion,) = result.agent_suggestions
    assert suggestion["streaming"] is False
    assert result.model.calls == 1


def test_ask_when_the_anchor_is_gone_on_the_retry_too_it_fails_doc_busy():
    result = run("ask", scenario({"at": 1000, "person": "ana", "do": "deleteBlock", "block": GAMMA}),
                 ModelScript(["<p>An ans", "wer</p>"]), lag_waits=2, title_gate=hides("Gamma three"))
    assert result.statuses == [RUNNING, FAILED]
    assert result.last.reason == "doc_busy"
    assert result.model.calls == 0 and result.agent_suggestions == []
    assert result.texts == ["Alpha one", "Beta two"]


def test_ask_when_a_person_rejects_the_answer_mid_stream_the_model_stops_and_the_run_is_done():
    result = run("ask", scenario({"at": 1200, "person": "ana", "do": "reject", "suggestion": 0}),
                 ModelScript(["<p>Part", "ial</p>"], gates={1: never}))
    assert result.statuses == [RUNNING, DONE]
    assert result.model.delivered == ["<p>Part"] and not result.model.finished
    assert result.agent_suggestions == []
    assert result.texts == ["Alpha one", "Beta two", "Gamma three"]


def test_ask_when_docassist_is_closed_mid_run_the_run_is_stopped():
    result = run("ask", scenario({"at": 1200, "do": "closeRequest"}),
                 ModelScript(["<p>Part", "ial</p>"], gates={1: never}))
    assert result.statuses == [RUNNING, STOPPED]
    assert result.last.reason == "request_closed"
    assert not result.model.finished
    assert result.agent_suggestions == []


def test_a_run_with_no_writer_connected_fails_no_writer():
    # The writer connected and left before the agent says hello: the server has no one to save its suggestions.
    leaving = scenario({"at": 100, "person": "ana", "do": "leave"}, seeded=False)
    leaving["steps"].insert(0, {"at": 0, "person": "ana", "do": "connect"})
    result = run("ask", leaving, ModelScript(["<p>x</p>"]), seed=None, retry_no_writer=False)
    assert result.statuses == [RUNNING, FAILED]
    assert result.last.reason == "no_writer"
    assert result.model.calls == 0


# --- Review ----------------------------------------------------------------------------------------------------


def test_review_while_a_person_edits_a_noted_block_the_stale_note_is_retried_once_and_lands():
    reply = findings(finding("Alpha one", "Say what Alpha is"), finding("Beta two", "Unclear"))
    result = run("review", scenario({"at": 1000, "person": "ana", "do": "type", "text": "!", "offset": END_BETA}),
                 ModelScript([reply]), lag_waits=1, title_gate=shows("Beta two!"))
    assert_done_with_usage(result)
    assert result.texts == ["Alpha one", "Beta two!", "Gamma three"]
    assert sorted(n["text"] for n in result.final["notes"]) == ["Say what Alpha is", "Unclear"]
    assert all(n["source"] == "agent" and n["requestId"] == "req-sim" for n in result.final["notes"])


def test_review_when_a_noted_block_stays_stale_after_the_retry_its_note_is_skipped_and_the_rest_stay():
    reply = findings(finding("Alpha one", "Say what Alpha is"), finding("Beta two", "Unclear"))
    result = run("review", scenario({"at": 1000, "person": "ana", "do": "type", "text": "!", "offset": END_BETA}),
                 ModelScript([reply]), lag_waits=2, title_gate=shows("Beta two!"))
    assert_done_with_usage(result)
    assert [n["text"] for n in result.final["notes"]] == ["Say what Alpha is"]


def test_review_replacement_on_a_block_with_a_pending_suggestion_keeps_the_note():
    reply = findings(finding("Alpha", "Name it", replacement="Omega"), finding("one", "Too vague", replacement="1"))
    result = run("review", scenario(), ModelScript([reply]))
    assert_done_with_usage(result)
    assert sorted(n["text"] for n in result.final["notes"]) == ["Name it", "Too vague"]
    # The second replacement meets the first one's pending suggestion: refused, its note stays.
    assert len(result.agent_suggestions) == 1
    assert result.texts == ["Alpha one", "Beta two", "Gamma three"]
