"""
One Clio request from start to end, as its Docassist row sees it (Gaia Docs D-008):

1. report `running`; when Gaia refuses it (the row is gone, or already stopped) or can't
   be reached, the request is not run. A proactive row is created running (Clio created it), so
   this step is skipped for it;
2. run the pipeline;
3. report how it ended: `done`, `failed` with a reason, or `stopped` (also when Ares
   cancels the run, e.g. on shutdown), with the tokens and cost it spent and when it finished.

report_dropped reports a request Ares stopped before it ran as `stopped` straight away.

A report that fails is logged, never retried: the row stays where it was and Gaia owns
what happens to it. The prompt is never logged.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Callable

from app.schemas.clio import (
    REASON_MAX, ClioOutcome, ClioRequest, ClioUsage, DocassistReport, DocassistStatus, ReportRefused)
from app.schemas.clio_proactive import KIND_PROACTIVE
from app.services.clio_ports import ClioPipeline, ClioPipelineError, DocassistReporter

logger = logging.getLogger(__name__)

TERMINAL = (DocassistStatus.DONE, DocassistStatus.FAILED, DocassistStatus.STOPPED)
CANCELLED_REASON = "Ares stopped before the request finished"


def utc_now() -> str:
    """Now in UTC, in Gaia's datetime format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


async def run_request(pipeline: ClioPipeline, reporter: DocassistReporter, request: ClioRequest,
                      now: Callable[[], str] = utc_now) -> None:
    finished = False
    try:
        if request.kind != KIND_PROACTIVE and not await _report(reporter, request,
                                                                DocassistReport(DocassistStatus.RUNNING)):
            logger.error("Clio request %s was not run; its Docassist row stays as Gaia has it", request.requestId)
            return
        try:
            outcome = await pipeline.run(request)
        except ClioPipelineError as e:
            outcome = ClioOutcome(DocassistStatus.FAILED, e.usage, str(e))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # Only the type: the message or traceback could hold the prompt.
            logger.error("Clio request %s failed: %s", request.requestId, type(e).__name__)
            outcome = ClioOutcome(DocassistStatus.FAILED, reason=f"Clio failed: {type(e).__name__}")
        if outcome.status not in TERMINAL:
            outcome = ClioOutcome(DocassistStatus.FAILED, outcome.usage,
                                  f"Clio ended the request as {outcome.status.value}")
        await _report(reporter, request, _final(outcome, now))
        finished = True
    except asyncio.CancelledError:
        # Cancelled in any step (running report, pipeline or final report): the row must not stay running.
        if not finished:
            await _report(reporter, request,
                          _final(ClioOutcome(DocassistStatus.STOPPED, reason=CANCELLED_REASON), now))
        raise


async def report_dropped(reporter: DocassistReporter, request: ClioRequest,
                         now: Callable[[], str] = utc_now) -> None:
    """A request that never ran because Ares stopped: stopped, with nothing spent."""
    await _report(reporter, request, _final(ClioOutcome(DocassistStatus.STOPPED, reason=CANCELLED_REASON), now))


def _final(outcome: ClioOutcome, now: Callable[[], str]) -> DocassistReport:
    reason = (outcome.reason or None) if outcome.status != DocassistStatus.DONE else None
    if outcome.status == DocassistStatus.FAILED and not reason:
        reason = "Clio failed"
    return DocassistReport(outcome.status, reason[:REASON_MAX] if reason else None,
                           outcome.usage or ClioUsage(), now())


async def _report(reporter: DocassistReporter, request: ClioRequest, report: DocassistReport) -> bool:
    """Whether Gaia stored the update; a refusal or failure is logged."""
    try:
        result = await reporter.report(request.requestId, request.agentId, report)
    except Exception as e:
        # Only the type and status: an error message may carry Gaia's detail.
        logger.error("Could not report %s for Clio request %s: %s %s", report.status.value, request.requestId,
                     type(e).__name__, getattr(e, "status", "") or "")
        return False
    if isinstance(result, ReportRefused):
        logger.warning("Gaia refused %s for Clio request %s (%s)", report.status.value, request.requestId,
                       result.status)
        return False
    logger.info("Clio request %s (%s) is %s", request.requestId, request.kind, report.status.value)
    return True
