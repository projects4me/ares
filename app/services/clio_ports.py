"""
The ports a Clio run depends on, so the services never import a gateway or a model.

- ClioPipeline: works one request (the gate and writer of Clio D-004, built in the
  pipeline issue) and returns how it ended, with what it spent.
- DocassistReporter: writes a status update to the request's Docassist row as its agent
  (adapters.gaia_docassist.GaiaDocassistClient).
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional, Protocol, Union

from app.schemas.clio import ClioOutcome, ClioRequest, ClioUsage, DocassistReport, ReportRefused, ReportStored
from app.schemas.grounding import GroundingResult


if TYPE_CHECKING:
    from app.services.clio_work import ClioWork


class ClioPipelineError(Exception):
    """A pipeline failure whose message is fit to show the person (it never holds their text),
    with what the run spent before it failed."""

    def __init__(self, reason: str, usage: Optional[ClioUsage] = None):
        super().__init__(reason)
        self.usage = usage or ClioUsage()


class ClioPipeline(ABC):
    """Works one Clio request to its end."""

    @abstractmethod
    async def run(self, request: ClioRequest) -> ClioOutcome:
        """How the request ended. Raising (ClioPipelineError for a reason to show) is a failure;
        a cancelled run is stopped."""


class DocassistReporter(Protocol):
    """Writes a Clio run's status and usage to its Docassist row (a structural type, so the gateway
    needs no import from the service layer)."""

    async def report(self, request_id: str, agent_id: str,
                     report: DocassistReport) -> Union[ReportStored, ReportRefused]:
        """Store the update; a refused one comes back as ReportRefused."""


class ClioHandler(Protocol):
    """Does the work of one request kind (ask, review) inside the pipeline's session."""

    async def handle(self, work: "ClioWork") -> None:
        """Returns when the work is done. Raises ClioPipelineError with a reason to fail the request."""


class ModelConfigSource(Protocol):
    """Reads an agent's `modelConfig` (Clio D-001); None when it has none or can't be read."""

    async def model_config(self, agent_id: str) -> Optional[Any]: ...


class DocTitleSource(Protocol):
    """Reads a doc's title as the request's agent (adapters.gaia_docassist.GaiaDocassistClient); empty when refused."""

    async def doc_title(self, doc_id: str, agent_id: str) -> str: ...


class SuggestionEvidenceSink(Protocol):
    """Takes the grounding result of each suggestion Clio makes (Clio D-005). Where it attaches to the
    suggestion is the evidence-on-suggestions contract's to decide; for now it only counts
    (services.clio_evidence_counter.CountingEvidenceSink)."""

    def record(self, result: GroundingResult) -> None: ...
