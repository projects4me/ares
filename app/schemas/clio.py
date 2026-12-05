"""
The Clio intake contract and what a Clio run reports back.

- ClioRequest: the body Gaia (core/services/LLM.php) POSTs to /clio/requests for a
  Docassist row (Gaia Docs D-008) it accepted.
- ClioOutcome / ClioUsage: what the Clio pipeline returns for one request.
- DocassistReport: the status and usage Clio writes back to the Docassist row.

The router validates against ClioRequest, the services work on the rest and the Gaia
gateway (adapters.gaia_docassist) sends DocassistReport, so they live outside all three.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ID_MAX = 64
PROMPT_MAX = 20000
REASON_MAX = 500
BLOCK_IDS_MAX = 50

RecordId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=ID_MAX)]

BlockId = Annotated[str, StringConstraints(pattern=r"^[0-9a-z]{12}$")]


class ClioRequest(BaseModel):
    """One AI request on a doc: Gaia has recorded it as a Docassist row and checked access and limits."""

    model_config = ConfigDict(extra="forbid")

    requestId: RecordId
    docId: RecordId
    projectId: RecordId
    kind: Literal["ask", "review"]
    prompt: Optional[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=PROMPT_MAX)]] = None
    agentId: RecordId
    actedFor: RecordId
    blockIds: Optional[Annotated[list[BlockId], Field(max_length=BLOCK_IDS_MAX)]] = None

    @model_validator(mode="after")
    def _prompt_required_on_ask(self):
        if self.kind == "ask" and self.prompt is None:
            raise ValueError("prompt is required on kind ask")
        return self

    @model_validator(mode="after")
    def _selection_only_on_ask(self):
        if self.blockIds and self.kind == "review":
            raise ValueError("blockIds is only accepted on kind ask")
        return self

    def __repr__(self) -> str:
        # Never the prompt: it is the person's text.
        return (f"ClioRequest(requestId={self.requestId!r}, docId={self.docId!r}, kind={self.kind!r}, "
                f"agentId={self.agentId!r}, blockIds={len(self.blockIds or [])})")

    __str__ = __repr__


class DocassistStatus(str, Enum):
    """The Docassist statuses Clio sets; Gaia accepts them only moving forward."""

    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass(frozen=True)
class ClioUsage:
    """What a run spent on the models."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True)
class ClioOutcome:
    """How a pipeline run ended: done, failed (with a reason) or stopped, with what it spent."""

    status: DocassistStatus
    usage: ClioUsage = field(default_factory=ClioUsage)
    reason: Optional[str] = None


@dataclass(frozen=True)
class DocassistReport:
    """One update of a Docassist row: running, or how it ended with usage and when (UTC, Y-m-d H:i:s)."""

    status: DocassistStatus
    reason: Optional[str] = None
    usage: Optional[ClioUsage] = None
    date_finished: Optional[str] = None


@dataclass(frozen=True)
class ReportStored:
    """Gaia stored the update."""

    request_id: str


@dataclass(frozen=True)
class ReportRefused:
    """Gaia did not store the update: the row is gone (404) or the status would move backwards (409)."""

    request_id: str
    status: int
