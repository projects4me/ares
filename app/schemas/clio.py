"""
The Clio intake contract and what a Clio run reports back.

- ClioRequest / ClioIntakeRequest: the body Gaia (core/services/LLM.php) POSTs to /clio/requests for a
  Docassist row (Gaia Docs D-008) it accepted, with the acting agent's `modelConfig` and the
  project's AI `provider` (Projectai) as Gaia had them when it accepted the request (Clio D-007).
- ClioOutcome / ClioUsage: what the Clio pipeline returns for one request.
- DocassistReport: the status and usage Clio writes back to the Docassist row.

The router validates against ClioRequest, the services work on the rest and the Gaia
gateway (adapters.gaia_docassist) sends DocassistReport, so they live outside all three.
"""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

ID_MAX = 64
PROMPT_MAX = 20000
REASON_MAX = 500
BLOCK_IDS_MAX = 50
PROVIDER_MAX = 50  # Projectai.provider is varchar(50)
HASH_MAX = 128
MODEL_CONFIG_MAX = 4096  # characters of the modelConfig object as JSON; Clio reads three small keys from it

RecordId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=ID_MAX)]

BLOCK_ID_PATTERN = r"^[0-9a-z]{12}$"
BlockId = Annotated[str, StringConstraints(pattern=BLOCK_ID_PATTERN)]
BlockHash = Annotated[str, StringConstraints(min_length=1, max_length=HASH_MAX)]


class ClioRequest(BaseModel):
    """One AI request on a doc: Gaia has recorded it as a Docassist row and checked access and limits.

    A proactive one is built by Clio itself (services.clio_proactive_starter) after it created the row, with
    blockIds the blocks it may act in and blockHashes the hash of each as the trigger saw it (the run ends with
    no suggestion when a block changed since); Gaia's intake (ClioIntakeRequest) never takes that kind."""

    model_config = ConfigDict(extra="forbid")

    requestId: RecordId
    docId: RecordId
    projectId: RecordId
    kind: Literal["ask", "review", "proactive"]
    prompt: Optional[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=PROMPT_MAX)]] = None
    agentId: RecordId
    actedFor: RecordId
    blockIds: Optional[Annotated[list[BlockId], Field(max_length=BLOCK_IDS_MAX)]] = None
    blockHashes: Optional[Annotated[Dict[BlockId, BlockHash], Field(max_length=BLOCK_IDS_MAX)]] = None
    # Clio D-007: the agent's runtime config (Clio validates its keys and falls back to env) and the
    # project's provider; both optional, so a Gaia that does not send them yet still gets the env settings.
    modelConfig: Optional[Dict[str, Any]] = None
    provider: Optional[Annotated[str, StringConstraints(strip_whitespace=True, max_length=PROVIDER_MAX)]] = None

    @field_validator("modelConfig")
    @classmethod
    def _model_config_is_small(cls, value):
        if value is not None and len(json.dumps(value, default=str)) > MODEL_CONFIG_MAX:
            raise ValueError(f"modelConfig is longer than {MODEL_CONFIG_MAX} characters as JSON")
        return value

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

    @model_validator(mode="after")
    def _hashes_only_on_proactive(self):
        if self.blockHashes is not None and self.kind != "proactive":
            raise ValueError("blockHashes is only accepted on kind proactive")
        return self

    def __repr__(self) -> str:
        # Never the prompt: it is the person's text.
        return (f"ClioRequest(requestId={self.requestId!r}, docId={self.docId!r}, kind={self.kind!r}, "
                f"agentId={self.agentId!r}, blockIds={len(self.blockIds or [])}, provider={self.provider!r})")

    __str__ = __repr__


class ClioIntakeRequest(ClioRequest):
    """What Gaia may POST to /clio/requests: an ask or a review. Proactive runs start in Clio, never from Gaia."""

    kind: Literal["ask", "review"]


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
