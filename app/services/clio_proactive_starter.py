"""
Starts one proactive Clio run (Clio D-002), the one entry point the proactive trigger (Clio D-004's rules
and gate) calls:

1. read the doc's AI mode and its opt-outs as the ares service;
2. ask ProactivePolicy whether and in which blocks Clio may act;
3. create the proactive Docassist row as the agent, for the person whose edit triggered it; a refusal
   (mode, opt-out, a 429 budget, the agent's rights) means no run;
4. queue the run on the Clio runner under that row's id, with the allowed blocks, so it goes through the
   same run path as an asked request (collab session, status and usage reported on the row, aa-5317), but
   without the `running` report: Gaia created the row running.
   When the runner can't take it, the row is reported failed straight away, so it does not stay running.

Nothing here raises to the trigger: a Gaia failure is logged (type only) and the run does not start.
"""

import logging
from typing import Callable, Optional, Union

from pydantic import ValidationError

from app.schemas.clio import ClioRequest, DocassistReport, DocassistStatus, ReportRefused
from app.schemas.clio_proactive import (
    KIND_PROACTIVE, NOT_STARTED_BUSY, PROACTIVE_MODES, NOT_STARTED_GAIA_ERROR, NOT_STARTED_REFUSED, ProactiveNotStarted,
    ProactiveStarted, ProactiveTrigger, RowRefused)
from app.services.clio_ports import DocAISettings, DocassistReporter, ProactiveRowCreator
from app.services.clio_proactive_policy import ProactivePolicy
from app.services.clio_run_service import utc_now
from app.services.clio_runner import Submitted

logger = logging.getLogger(__name__)

BUSY_REASON = "Clio was too busy to run it"

Submit = Callable[..., Submitted]  # ClioRunner.submit: (request, announce_running=...)


class ProactiveStarter:
    """Owns the steps between a proactive trigger and a queued run."""

    def __init__(self, settings: DocAISettings, rows: ProactiveRowCreator, reporter: DocassistReporter,
                 submit: Submit, policy: Optional[ProactivePolicy] = None, now: Callable[[], str] = utc_now):
        self._settings = settings
        self._rows = rows
        self._reporter = reporter
        self._submit = submit
        self._policy = policy or ProactivePolicy()
        self._now = now

    async def start(self, trigger: ProactiveTrigger) -> Union[ProactiveStarted, ProactiveNotStarted]:
        try:
            ai_mode = await self._settings.ai_mode(trigger.doc_id)
            # The opt-outs only matter where Clio may act on its own.
            opted_out = (await self._settings.opted_out(trigger.doc_id) if ai_mode in PROACTIVE_MODES
                         else frozenset())
        except Exception as e:
            return self._gaia_failed("read the doc's AI settings", trigger, e)
        decision = self._policy.decide(trigger, ai_mode, opted_out)
        if not decision.allowed:
            logger.info("No proactive run on doc %s: %s", trigger.doc_id, decision.reason)
            return ProactiveNotStarted(decision.reason)
        try:
            row = await self._rows.create_proactive(trigger.doc_id, trigger.agent_id, trigger.triggered_by)
        except Exception as e:
            return self._gaia_failed("create the proactive row", trigger, e)
        if isinstance(row, RowRefused):
            logger.info("Gaia refused a proactive run on doc %s (%s %s)", trigger.doc_id, row.status, row.code)
            return ProactiveNotStarted(NOT_STARTED_REFUSED, row.code or str(row.status))
        try:
            request = ClioRequest(requestId=row.request_id, docId=trigger.doc_id, projectId=trigger.project_id,
                                  kind=KIND_PROACTIVE, agentId=trigger.agent_id, actedFor=trigger.triggered_by,
                                  blockIds=list(decision.block_ids),
                                  blockHashes={block_id: trigger.block_hashes[block_id] for block_id
                                               in decision.block_ids if block_id in trigger.block_hashes},
                                  modelConfig=trigger.model_config,
                                  provider=trigger.provider)
        except ValidationError as e:
            await self._close_row(row.request_id, trigger.agent_id, "Clio could not build the run")
            logger.error("Proactive run %s on doc %s is invalid: %s errors", row.request_id, trigger.doc_id,
                         e.error_count())
            return ProactiveNotStarted(NOT_STARTED_REFUSED, "invalid")
        try:
            # Gaia created the row running, so the run reports only how it ended.
            submitted = self._submit(request, announce_running=False)
        except Exception as e:
            logger.error("Could not queue proactive run %s: %s", row.request_id, type(e).__name__)
            submitted = None
        if submitted not in (Submitted.QUEUED, Submitted.ALREADY_QUEUED):
            await self._close_row(row.request_id, trigger.agent_id, BUSY_REASON)
            return ProactiveNotStarted(NOT_STARTED_BUSY)
        logger.info("Proactive run %s on doc %s is queued in %s blocks", row.request_id, trigger.doc_id,
                    len(decision.block_ids))
        return ProactiveStarted(row.request_id)

    async def _close_row(self, request_id: str, agent_id: str, reason: str) -> None:
        """Report the row failed, so a run that will never happen does not stay running."""
        report = DocassistReport(DocassistStatus.FAILED, reason, None, self._now())
        try:
            result = await self._reporter.report(request_id, agent_id, report)
        except Exception as e:
            logger.error("Could not close proactive run %s: %s", request_id, type(e).__name__)
            return
        if isinstance(result, ReportRefused):
            logger.warning("Gaia refused to close proactive run %s (%s)", request_id, result.status)

    @staticmethod
    def _gaia_failed(step: str, trigger: ProactiveTrigger, error: Exception) -> ProactiveNotStarted:
        # Only the type and status: an error message may carry Gaia's detail.
        logger.error("Could not %s for doc %s: %s %s", step, trigger.doc_id, type(error).__name__,
                     getattr(error, "status", "") or "")
        return ProactiveNotStarted(NOT_STARTED_GAIA_ERROR, type(error).__name__)
