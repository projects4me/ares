"""
Model-call metrics with OpenTelemetry's GenAI semantic conventions.

The conventions are in Development status and still get renamed, so one version is pinned here:
the names and attribute keys below are the only place that knows them. When the conventions
move, change this module and CONVENTIONS_VERSION together.

  CONVENTIONS_VERSION = 1.37.0
  https://github.com/open-telemetry/semantic-conventions/tree/v1.37.0/docs/gen-ai

Instruments:
  gen_ai.client.operation.duration  histogram  in seconds
  gen_ai.client.token.usage         histogram  in tokens, one point per gen_ai.token.type (input, output)
each with gen_ai.operation.name, gen_ai.request.model, gen_ai.provider.name and an outcome
attribute ("success" or "error"). Prompt and completion text are never recorded.

p4m_genai_cost_usd is not recorded: the adapters do not know a price per model.
Metrics are off until install() is given a recorder; until then record() does nothing.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

CONVENTIONS_VERSION = "1.37.0"

DURATION = "gen_ai.client.operation.duration"
TOKEN_USAGE = "gen_ai.client.token.usage"

OPERATION_NAME = "gen_ai.operation.name"
REQUEST_MODEL = "gen_ai.request.model"
PROVIDER_NAME = "gen_ai.provider.name"
TOKEN_TYPE = "gen_ai.token.type"
OUTCOME = "outcome"

OPERATION_CHAT = "chat"
SUCCESS = "success"
ERROR = "error"


class GenAIMetrics:
    """Records one model call: its duration and the tokens it used."""

    def __init__(self, meter):
        self._duration = meter.create_histogram(DURATION, unit="s", description="Model call duration")
        self._tokens = meter.create_histogram(TOKEN_USAGE, unit="{token}", description="Tokens used by model calls")

    def record(self, provider: str, model: str, seconds: float, success: bool,
               input_tokens: Optional[int] = None, output_tokens: Optional[int] = None,
               operation: str = OPERATION_CHAT) -> None:
        attributes = {
            OPERATION_NAME: operation,
            REQUEST_MODEL: model,
            PROVIDER_NAME: provider,
            OUTCOME: SUCCESS if success else ERROR,
        }
        self._duration.record(seconds, attributes)
        for token_type, count in (("input", input_tokens), ("output", output_tokens)):
            if count is not None:
                self._tokens.record(count, {**attributes, TOKEN_TYPE: token_type})


_recorder: Optional[GenAIMetrics] = None


def install(recorder: Optional[GenAIMetrics]) -> None:
    """Set (or with None, remove) the recorder the adapters report to."""
    global _recorder
    _recorder = recorder


def record(provider: str, model: str, seconds: float, success: bool,
           input_tokens: Optional[int] = None, output_tokens: Optional[int] = None,
           operation: str = OPERATION_CHAT) -> None:
    """Report one model call; a no-op when metrics are off. Never raises into the caller."""
    if _recorder is None:
        return
    try:
        _recorder.record(provider, model, seconds, success, input_tokens, output_tokens, operation)
    except Exception:
        logger.warning("GenAI metric recording failed", exc_info=True)
