"""Starting a proactive Clio run: settings read, policy, the Docassist row, then the shared run path.
Gaia and the models are faked."""

import asyncio
import functools
import logging

from app.adapters.gaia_errors import GaiaUnavailable
from app.schemas.clio import ClioOutcome, ClioUsage, DocassistStatus, ReportStored
from app.schemas.clio_proactive import (
    ProactiveNotStarted, ProactiveStarted, ProactiveTrigger, RowCreated, RowRefused)
from app.services.clio_ports import ClioPipeline
from app.services.clio_proactive_starter import BUSY_REASON, ProactiveStarter
from app.services.clio_run_service import run_request
from app.services.clio_runner import ClioRunner, Submitted

NOW = "2026-12-06 10:00:00"
MINE = "aaaaaaaaaaa1"
THEIRS = "bbbbbbbbbbb1"
USAGE = ClioUsage(10, 5, 0.001)


class FakeSettings:
    def __init__(self, mode="everywhere", opted_out=frozenset(), fail=False):
        self.mode = mode
        self.opted = opted_out
        self.fail = fail
        self.calls = []

    async def ai_mode(self, doc_id):
        self.calls.append(("ai_mode", doc_id))
        if self.fail:
            raise GaiaUnavailable("Gaia GET doc returned 503: down", 503)
        return self.mode

    async def opted_out(self, doc_id):
        self.calls.append(("opted_out", doc_id))
        return self.opted


class FakeRows:
    def __init__(self, answer=None, fail=False):
        self.answer = answer or RowCreated("row-1")
        self.fail = fail
        self.created = []

    async def create_proactive(self, doc_id, agent_id, requested_by):
        self.created.append((doc_id, agent_id, requested_by))
        if self.fail:
            raise GaiaUnavailable("Gaia POST docassist returned 503: down", 503)
        return self.answer


class FakeReporter:
    def __init__(self):
        self.reports = []

    async def report(self, request_id, agent_id, report):
        self.reports.append((request_id, agent_id, report))
        return ReportStored(request_id)


class FakePipeline(ClioPipeline):
    def __init__(self):
        self.requests = []

    async def run(self, request):
        self.requests.append(request)
        return ClioOutcome(DocassistStatus.DONE, USAGE)


def make_trigger(blocks=None):
    return ProactiveTrigger("doc-1", "proj-1", "agent-clio", "me",
                            blocks or {MINE: frozenset({"me"}), THEIRS: frozenset({"colleague"})},
                            model_config={"model": "m"}, provider="anthropic",
                            block_hashes={MINE: "h-mine", THEIRS: "h-theirs"})


def start(settings=None, rows=None, reporter=None, submit=None, trigger=None):
    submitted = []

    def default_submit(request, **options):
        assert options == {"announce_running": False}  # Gaia created the row running
        submitted.append(request)
        return Submitted.QUEUED

    starter = ProactiveStarter(settings or FakeSettings(), rows or FakeRows(), reporter or FakeReporter(),
                               submit or default_submit, now=lambda: NOW)
    return asyncio.run(starter.start(trigger or make_trigger())), submitted


def test_off_or_asked_reads_no_opt_outs_creates_no_row_and_runs_nothing():
    for mode in ("off", "asked"):
        settings, rows = FakeSettings(mode), FakeRows()
        result, submitted = start(settings, rows)
        assert result == ProactiveNotStarted("ai_mode")
        assert settings.calls == [("ai_mode", "doc-1")] and rows.created == [] and submitted == []


def test_an_opted_out_person_gets_no_row_and_no_run():
    rows = FakeRows()
    result, submitted = start(FakeSettings(opted_out=frozenset({"me"})), rows)
    assert result == ProactiveNotStarted("opted_out")
    assert rows.created == [] and submitted == []


def test_mine_queues_a_run_limited_to_the_persons_blocks_under_the_rows_id():
    rows = FakeRows()
    result, [request] = start(FakeSettings("mine"), rows)
    assert result == ProactiveStarted("row-1")
    assert rows.created == [("doc-1", "agent-clio", "me")]
    assert (request.requestId, request.kind, request.blockIds) == ("row-1", "proactive", [MINE])
    assert request.blockHashes == {MINE: "h-mine"}
    assert (request.docId, request.projectId, request.agentId, request.actedFor) == \
        ("doc-1", "proj-1", "agent-clio", "me")
    assert request.modelConfig == {"model": "m"} and request.provider == "anthropic" and request.prompt is None


def test_everywhere_skips_blocks_an_opted_out_person_wrote():
    _, [request] = start(FakeSettings(opted_out=frozenset({"colleague"})))
    assert request.blockIds == [MINE]


def test_a_refused_docassist_create_stops_the_run():
    for status, code in ((429, "budget_month"), (422, "opted_out"), (403, "")):
        result, submitted = start(rows=FakeRows(RowRefused(status, code)))
        assert result == ProactiveNotStarted("refused", code or str(status))
        assert submitted == []


def test_gaia_down_starts_nothing_and_logs_only_the_type(caplog):
    caplog.set_level(logging.ERROR)
    result, submitted = start(FakeSettings(fail=True))
    assert result == ProactiveNotStarted("gaia_error", "GaiaUnavailable") and submitted == []
    rows = FakeRows(fail=True)
    result, submitted = start(rows=rows)
    assert result == ProactiveNotStarted("gaia_error", "GaiaUnavailable") and submitted == []
    assert "down" not in caplog.text


def test_a_busy_runner_closes_the_row_as_failed():
    reporter = FakeReporter()
    result, _ = start(reporter=reporter, submit=lambda request: Submitted.FULL)
    assert result == ProactiveNotStarted("busy")
    [(request_id, agent_id, report)] = reporter.reports
    assert (request_id, agent_id, report.status, report.reason, report.date_finished) == \
        ("row-1", "agent-clio", DocassistStatus.FAILED, BUSY_REASON, NOW)


def test_a_runner_that_raises_closes_the_row_and_does_not_raise():
    def broken_submit(request, **options):
        raise RuntimeError("runner stopped")

    reporter = FakeReporter()
    result, _ = start(reporter=reporter, submit=broken_submit)
    assert result == ProactiveNotStarted("busy")
    [(request_id, _, report)] = reporter.reports
    assert (request_id, report.status, report.reason) == ("row-1", DocassistStatus.FAILED, BUSY_REASON)


def test_the_run_goes_through_the_shared_run_path_and_reports_its_end():
    async def scenario():
        pipeline, reporter = FakePipeline(), FakeReporter()
        runner = ClioRunner(functools.partial(run_request, pipeline, reporter, now=lambda: NOW),
                            max_size=5, concurrency=1)
        runner.start()
        starter = ProactiveStarter(FakeSettings("mine"), FakeRows(), reporter, runner.submit, now=lambda: NOW)
        result = await starter.start(make_trigger())
        await runner.join()
        await runner.stop()
        return result, pipeline, reporter

    result, pipeline, reporter = asyncio.run(scenario())
    assert result == ProactiveStarted("row-1")
    assert [(r.requestId, r.kind) for r in pipeline.requests] == [("row-1", "proactive")]
    # The row was created running: only the end is reported, with what the run spent.
    assert [(rid, r.status, r.usage) for rid, _, r in reporter.reports] == [("row-1", DocassistStatus.DONE, USAGE)]
