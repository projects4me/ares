"""
What a proactive Clio run is decided on and what comes of it (Clio D-002, Gaia Docs D-013).

- AI modes: a doc's `aiMode` in Gaia. Clio acts on its own only in `mine` (in blocks the triggering person
  wrote) and `everywhere`; never in `off` or `asked`.
- ProactiveTrigger: what the trigger (Clio D-004's rules and gate) hands the starter: the doc, the agent,
  the person whose edit triggered it and the blocks it would act in, each with who wrote it.
- ProactiveDecision: what the policy allows: the blocks the run may act in, or why it may not run.
- RowCreated / RowRefused: Gaia's answer to the proactive Docassist row Clio creates before each run.
- ProactiveStarted / ProactiveNotStarted: what the starter tells the trigger.

The adapters, the policy and the starter all use these, so they live outside all three.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

AI_MODE_OFF = "off"
AI_MODE_ASKED = "asked"
AI_MODE_MINE = "mine"
AI_MODE_EVERYWHERE = "everywhere"
PROACTIVE_MODES = (AI_MODE_MINE, AI_MODE_EVERYWHERE)

KIND_PROACTIVE = "proactive"

# Why a proactive run did not start; the trigger may log them, a person never sees them.
NOT_STARTED_AI_MODE = "ai_mode"
NOT_STARTED_OPTED_OUT = "opted_out"
NOT_STARTED_NO_BLOCKS = "no_blocks"
NOT_STARTED_REFUSED = "refused"
NOT_STARTED_GAIA_ERROR = "gaia_error"
NOT_STARTED_BUSY = "busy"


@dataclass(frozen=True)
class ProactiveTrigger:
    """One edit Clio would act on by itself.

    blocks maps each block id the run would act in to the people who wrote it; an empty set means the
    author is unknown, and such a block is never acted in (the policy fails closed). block_hashes holds each
    block's hash as the trigger saw it; the run acts only in blocks that still have it."""

    doc_id: str
    project_id: str
    agent_id: str
    triggered_by: str
    blocks: Mapping[str, FrozenSet[str]]
    model_config: Optional[Dict[str, Any]] = None
    provider: Optional[str] = None
    block_hashes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProactiveDecision:
    """Whether the run may start, and in which blocks (in the trigger's order)."""

    allowed: bool
    block_ids: Tuple[str, ...] = ()
    reason: Optional[str] = None


@dataclass(frozen=True)
class RowCreated:
    """Gaia created the proactive Docassist row (it starts running)."""

    request_id: str


@dataclass(frozen=True)
class RowRefused:
    """Gaia refused the row (4xx): the doc's mode, the person's opt-out, a budget (429) or the agent's rights.
    code is Gaia's reason code when it gave one."""

    status: int
    code: str = ""


@dataclass(frozen=True)
class ProactiveStarted:
    request_id: str


@dataclass(frozen=True)
class ProactiveNotStarted:
    reason: str
    detail: str = field(default="")


@dataclass(frozen=True)
class GaiaProactiveConfig:
    """What Gaia holds for a proactive run, as read: the project's Projectai (`enabled`, `agent_id`, `provider`),
    the acting agent's `modelConfig` and the doc's three nullable limits (None means the default). Unvalidated
    beyond its types; clio_proactive_config applies the defaults."""

    enabled: bool
    agent_id: Optional[str]
    provider: Optional[str]
    model_config: Optional[Dict[str, Any]]
    open_per_person: Optional[int]
    expiry_minutes: Optional[int]
    daily_budget_usd: Optional[float]


@dataclass(frozen=True)
class ProactiveDocConfig:
    """What a proactive run on a doc needs. The daily budget is Gaia's to enforce (`doc_budget`), so it is only
    carried here, never defaulted."""

    agent_id: str
    provider: Optional[str]
    model_config: Optional[Dict[str, Any]]
    open_per_person: int
    expiry_minutes: int
    daily_budget_usd: Optional[float] = None
