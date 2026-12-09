"""One Clio run as Docassist sees it: running, then done, failed or stopped with usage. No live model calls."""

import asyncio
import logging

from app.adapters.gaia_errors import GaiaUnavailable
from app.schemas.clio import (
    ClioOutcome, ClioRequest, ClioUsage, DocassistReport, DocassistStatus, ReportRefused, ReportStored)
from app.services.clio_ports import ClioPipeline, ClioPipelineError
from app.services.clio_run_service import CANCELLED_REASON, report_dropped, run_request

NOW = "2026-12-04 10:00:00"
PROMPT = "Rewrite the secret plan section"
USAGE = ClioUsage(input_tokens=1200, output_tokens=340, cost_usd=0.0123)


def make_request(request_id="req-1"):
    return ClioRequest(requestId=request_id, docId="doc-1", projectId="proj-1", kind="ask", prompt=PROMPT,
                       agentId="agent-clio", actedFor="user-1")


class FakeReporter:
    """Records each report; refuses or fails the statuses the test names."""

    def __init__(self):
        self.reports = []
        self.refuse = set()
        self.fail = set()

    async def report(self, request_id, agent_id, report: DocassistReport):
        self.reports.append((request_id, agent_id, report))
        if report.status in self.fail:
            raise GaiaUnavailable("Gaia PATCH docassist returned 503: down", 503)
        if report.status in self.refuse:
            return ReportRefused(request_id, 409)
        return ReportStored(request_id)

    def statuses(self):
        return [r.status for _, _, r in self.reports]


class FakePipeline(ClioPipeline):
    def __init__(self, outcome=None, error=None, wait=False):
        self.outcome = outcome or ClioOutcome(DocassistStatus.DONE, USAGE)
        self.error = error
        self.wait = wait
        self.started = asyncio.Event() if wait else None
        self.runs = []

    async def run(self, request):
        self.runs.append(request.requestId)
        if self.wait:
            self.started.set()
            await asyncio.Event().wait()
        if self.error:
            raise self.error
        return self.outcome


def run(pipeline, reporter, request=None, **options):
    asyncio.run(run_request(pipeline, reporter, request or make_request(), now=lambda: NOW, **options))


def test_reports_running_then_done_with_usage_and_finish_date():
    reporter = FakeReporter()
    run(FakePipeline(), reporter)
    assert reporter.reports == [
        ("req-1", "agent-clio", DocassistReport(DocassistStatus.RUNNING)),
        ("req-1", "agent-clio", DocassistReport(DocassistStatus.DONE, None, USAGE, NOW)),
    ]


def test_a_row_created_running_is_not_announced_so_only_its_end_is_reported():
    reporter = FakeReporter()
    pipeline = FakePipeline()
    request = ClioRequest(requestId="row-1", docId="doc-1", projectId="proj-1", kind="proactive",
                          agentId="agent-clio", actedFor="user-1", blockIds=["aaaaaaaaaaaa"])
    run(pipeline, reporter, request, announce_running=False)
    assert pipeline.runs == ["row-1"]
    assert reporter.reports == [("row-1", "agent-clio", DocassistReport(DocassistStatus.DONE, None, USAGE, NOW))]


def test_a_proactive_request_is_announced_unless_the_caller_says_not_to():
    reporter = FakeReporter()
    request = ClioRequest(requestId="row-1", docId="doc-1", projectId="proj-1", kind="proactive",
                          agentId="agent-clio", actedFor="user-1", blockIds=["aaaaaaaaaaaa"])
    run(FakePipeline(), reporter, request)
    assert reporter.reports[0][2] == DocassistReport(DocassistStatus.RUNNING)


def test_a_pipeline_error_is_failed_with_its_reason_and_usage():
    reporter = FakeReporter()
    run(FakePipeline(error=ClioPipelineError("The writer model is unavailable", USAGE)), reporter)
    assert reporter.reports[-1][2] == DocassistReport(DocassistStatus.FAILED, "The writer model is unavailable",
                                                      USAGE, NOW)


def test_an_unexpected_error_is_failed_with_its_type_only(caplog):
    reporter = FakeReporter()
    with caplog.at_level(logging.INFO):
        run(FakePipeline(error=RuntimeError(f"bad prompt: {PROMPT}")), reporter)
    final = reporter.reports[-1][2]
    assert final.status == DocassistStatus.FAILED
    assert final.reason == "Clio failed: RuntimeError"
    assert final.usage == ClioUsage() and final.date_finished == NOW


def test_a_stopped_outcome_is_reported_stopped():
    reporter = FakeReporter()
    outcome = ClioOutcome(DocassistStatus.STOPPED, USAGE, "Stopped by the writer")
    run(FakePipeline(outcome=outcome), reporter)
    assert reporter.reports[-1][2] == DocassistReport(DocassistStatus.STOPPED, "Stopped by the writer", USAGE, NOW)


def test_a_failed_outcome_without_reason_gets_one():
    reporter = FakeReporter()
    run(FakePipeline(outcome=ClioOutcome(DocassistStatus.FAILED)), reporter)
    assert reporter.reports[-1][2].reason == "Clio failed"


def test_a_running_outcome_is_not_an_end_and_reports_failed():
    reporter = FakeReporter()
    run(FakePipeline(outcome=ClioOutcome(DocassistStatus.RUNNING, USAGE)), reporter)
    assert reporter.reports[-1][2] == DocassistReport(DocassistStatus.FAILED, "Clio ended the request as running",
                                                      USAGE, NOW)


def test_a_done_outcome_drops_any_reason():
    reporter = FakeReporter()
    run(FakePipeline(outcome=ClioOutcome(DocassistStatus.DONE, USAGE, "ignored")), reporter)
    assert reporter.reports[-1][2].reason is None


def test_a_long_reason_is_cut():
    reporter = FakeReporter()
    run(FakePipeline(error=ClioPipelineError("x" * 900)), reporter)
    assert len(reporter.reports[-1][2].reason) == 500


def test_a_cancelled_run_reports_stopped_and_stays_cancelled():
    reporter = FakeReporter()
    pipeline = FakePipeline(wait=True)

    async def scenario():
        task = asyncio.create_task(run_request(pipeline, reporter, make_request(), now=lambda: NOW))
        await pipeline.started.wait()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return True
        return False

    assert asyncio.run(scenario())
    assert reporter.reports[-1][2] == DocassistReport(DocassistStatus.STOPPED, CANCELLED_REASON, ClioUsage(), NOW)


def test_a_refused_running_report_does_not_run_the_pipeline():
    reporter = FakeReporter()
    reporter.refuse.add(DocassistStatus.RUNNING)
    pipeline = FakePipeline()
    run(pipeline, reporter)
    assert pipeline.runs == []
    assert reporter.statuses() == [DocassistStatus.RUNNING]


def test_gaia_down_at_start_does_not_run_the_pipeline(caplog):
    reporter = FakeReporter()
    reporter.fail.add(DocassistStatus.RUNNING)
    pipeline = FakePipeline()
    with caplog.at_level(logging.ERROR):
        run(pipeline, reporter)
    assert pipeline.runs == []
    assert "Could not report running for Clio request req-1" in caplog.text


def test_a_failed_final_report_is_logged_not_raised(caplog):
    reporter = FakeReporter()
    reporter.fail.add(DocassistStatus.DONE)
    with caplog.at_level(logging.ERROR):
        run(FakePipeline(), reporter)
    assert reporter.statuses() == [DocassistStatus.RUNNING, DocassistStatus.DONE]
    assert "Could not report done for Clio request req-1" in caplog.text


def test_the_prompt_is_never_logged(caplog):
    with caplog.at_level(logging.DEBUG):
        run(FakePipeline(error=RuntimeError("boom")), FakeReporter())
        run(FakePipeline(), FakeReporter())
    assert PROMPT not in caplog.text


def test_a_dropped_request_is_reported_stopped():
    reporter = FakeReporter()
    asyncio.run(report_dropped(reporter, make_request("req-9"), now=lambda: NOW))
    assert reporter.reports == [
        ("req-9", "agent-clio", DocassistReport(DocassistStatus.STOPPED, CANCELLED_REASON, ClioUsage(), NOW))]


def test_an_unexpected_error_never_logs_its_message(caplog):
    with caplog.at_level(logging.DEBUG):
        run(FakePipeline(error=ValueError(f"input too long: {PROMPT}")), FakeReporter())
    assert PROMPT not in caplog.text
    assert "Clio request req-1 failed: ValueError" in caplog.text


class BlockingReporter(FakeReporter):
    """Stores every report, but blocks on the status the test names until cancelled."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.blocked = asyncio.Event()

    async def report(self, request_id, agent_id, report):
        if report.status == self.block and not self.blocked.is_set():
            self.blocked.set()
            await asyncio.Event().wait()
        return await super().report(request_id, agent_id, report)


def cancel_while_reporting(status):
    reporter = BlockingReporter(status)

    async def scenario():
        task = asyncio.create_task(run_request(FakePipeline(), reporter, make_request(), now=lambda: NOW))
        await reporter.blocked.wait()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return True
        return False

    assert asyncio.run(scenario())
    return reporter


def test_a_cancel_during_the_running_report_reports_stopped():
    reporter = cancel_while_reporting(DocassistStatus.RUNNING)
    assert reporter.statuses() == [DocassistStatus.STOPPED]


def test_a_cancel_during_the_final_report_reports_stopped():
    reporter = cancel_while_reporting(DocassistStatus.DONE)
    assert reporter.statuses() == [DocassistStatus.RUNNING, DocassistStatus.STOPPED]
