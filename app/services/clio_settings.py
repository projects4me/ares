"""
Settings of a Clio run: the model and token limit of its model calls, how long a refused write waits for the
feed before its one retry, and the per-model prices that turn tokens into a cost.

Where Clio D-001 says (the agent's `modelConfig`: `model`, `maxTokens`) they come from the agent; a missing or
invalid key falls back to env. The retry wait and the prices are env only.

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

logger = logging.getLogger(__name__)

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
    """base with the agent's valid `model` and `maxTokens`; anything else in modelConfig is ignored."""
    if not isinstance(model_config, dict):
        return base
    model = model_config.get("model")
    max_tokens = model_config.get("maxTokens")
    valid_tokens = isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0
    return ClioSettings(
        model=model.strip() if isinstance(model, str) and model.strip() else base.model,
        max_tokens=max_tokens if valid_tokens else base.max_tokens,
        retry_wait_seconds=base.retry_wait_seconds,
        prices=base.prices,
    )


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
