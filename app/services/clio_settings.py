"""
Settings of a Clio run: the model and token limit of its model calls, how long a refused write waits for the
feed before its one retry, and the per-model prices that turn tokens into a cost.

Where Clio D-001 and D-007 say, they come from the agent's `modelConfig`, which Gaia sends with the request:
`model` and `maxTokens`, and `models` with a model per role (`writer`: the ask and review answer; `validator`: the
grounding rewrite; `gate`: the proactive gate's decision, D-004). A role's model is `models.<role>`, else `model`,
else CLIO_MODEL, else the adapter's default; a missing or invalid key falls back that way. The retry wait and the
prices are env only.

Env:
- CLIO_MODEL: the model of the run's calls (default: the adapter's own)
- CLIO_MAX_TOKENS: token limit of one model call (default 4000)
- CLIO_RETRY_WAIT_SECONDS: how long a refused write waits for the next feed update (default 5)
- CLIO_MODEL_PRICES: JSON, USD per million tokens per model: {"model-name": {"input": 3, "output": 15}}
  (a model without a price costs 0)
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

WRITER = "writer"
VALIDATOR = "validator"
GATE = "gate"
ROLES = (WRITER, VALIDATOR, GATE)

logger = logging.getLogger(__name__)
MAX_MODEL_NAME = 200

DEFAULT_MAX_TOKENS = 4000
DEFAULT_RETRY_WAIT_SECONDS = 5.0


@dataclass(frozen=True)
class ModelPrice:
    """USD per million tokens."""

    input: float = 0.0
    output: float = 0.0


@dataclass(frozen=True)
class ClioSettings:
    model: Optional[str] = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    retry_wait_seconds: float = DEFAULT_RETRY_WAIT_SECONDS
    prices: Mapping[str, ModelPrice] = field(default_factory=dict)
    # The agent's model per role (ROLES); a role without one uses `model`.
    models: Mapping[str, str] = field(default_factory=dict)

    def model_for(self, role: str) -> Optional[str]:
        return self.models.get(role) or self.model

    def is_unpriced(self, model: Optional[str]) -> bool:
        """Prices are configured but none is set for this model, so its calls cost 0."""
        name = model or self.model
        return bool(self.prices and name and name not in self.prices)

    def cost_usd(self, model: Optional[str], input_tokens: int, output_tokens: int) -> float:
        price = self.prices.get(model or self.model or "")
        if price is None:
            return 0.0
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000


def settings_from_env() -> ClioSettings:
    return ClioSettings(
        model=os.getenv("CLIO_MODEL") or None,
        max_tokens=_positive(os.getenv("CLIO_MAX_TOKENS"), DEFAULT_MAX_TOKENS, int),
        retry_wait_seconds=_positive(os.getenv("CLIO_RETRY_WAIT_SECONDS"), DEFAULT_RETRY_WAIT_SECONDS, float),
        prices=_prices(os.getenv("CLIO_MODEL_PRICES")),
    )


def settings_for_agent(model_config: Any, base: ClioSettings) -> ClioSettings:
    """base with the agent's valid `model`, `maxTokens` and `models` (per role); anything else in modelConfig is
    ignored."""
    if not isinstance(model_config, dict):
        return base
    max_tokens = model_config.get("maxTokens")
    valid_tokens = isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0
    roles = model_config.get("models")
    roles = roles if isinstance(roles, dict) else {}
    models = {role: _model_name(roles.get(role)) for role in ROLES}
    return ClioSettings(
        model=_model_name(model_config.get("model")) or base.model,
        max_tokens=max_tokens if valid_tokens else base.max_tokens,
        retry_wait_seconds=base.retry_wait_seconds,
        prices=base.prices,
        models={role: model for role, model in models.items() if model},
    )


def _model_name(value: Any) -> Optional[str]:
    """A non-empty model name of at most MAX_MODEL_NAME characters, else None (the next fallback applies)."""
    name = value.strip() if isinstance(value, str) else ""
    return name if 0 < len(name) <= MAX_MODEL_NAME else None


def _positive(raw: Optional[str], default, cast):
    try:
        value = cast(raw) if raw else default
    except ValueError:
        return default
    return value if 0 < value < float("inf") else default


def _prices(raw: Optional[str]) -> Dict[str, ModelPrice]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return {str(model): ModelPrice(float(p.get("input") or 0), float(p.get("output") or 0))
                for model, p in data.items()}
    except (ValueError, TypeError, AttributeError):
        logger.warning("CLIO_MODEL_PRICES is not valid; model calls will cost 0")
        return {}
