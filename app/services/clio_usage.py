"""
Counts what a Clio run spends on the models: input and output tokens of every call, and the cost at the
per-model prices of the settings. Handlers make their streamed calls through the meter so none is missed.
"""

import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from app.adapters.base_ai_adapter import BaseAIAdapter, StreamResult
from app.schemas.clio import ClioUsage
from app.services.clio_settings import WRITER, ClioSettings

logger = logging.getLogger(__name__)


class ClioModelError(Exception):
    """A model call failed. Only the type is kept: the provider's message could hold the prompt."""

    def __init__(self, error_type: str, model: Optional[str] = None, not_found: bool = False):
        super().__init__(f"model call failed: {error_type}")
        self.error_type = error_type
        self.model = model
        self.not_found = not_found  # the provider does not know the model (HTTP 404): retired or misspelled


class UsageMeter:
    def __init__(self, settings: ClioSettings):
        self._settings = settings
        self._tokens: Dict[Optional[str], List[int]] = {}

    async def stream(self, adapter: BaseAIAdapter, messages: List[Dict[str, Any]], role: str = WRITER,
                     **kwargs) -> AsyncIterator[str]:
        """The reply's text deltas. Defaults to the settings' model for the role (clio_settings.ROLES) and token
        limit; raises ClioModelError."""
        kwargs.setdefault("max_tokens", self._settings.max_tokens)
        role_model = self._settings.model_for(role)
        if role_model:
            kwargs.setdefault("model", role_model)
        model = kwargs.get("model")
        try:
            async for item in adapter.chat_stream(messages, **kwargs):
                if isinstance(item, StreamResult):
                    self.add(model, item.input_tokens, item.output_tokens)
                else:
                    yield item
        except Exception as e:
            raise ClioModelError(type(e).__name__, model, getattr(e, "status_code", None) == 404) from None

    def add(self, model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]) -> None:
        entry = self._tokens.setdefault(model, [0, 0])
        entry[0] += input_tokens or 0
        entry[1] += output_tokens or 0

    def usage(self) -> ClioUsage:
        for model in self._tokens:
            if self._settings.is_unpriced(model):
                logger.warning("Clio: model %r has no price in CLIO_MODEL_PRICES; its calls cost 0",
                               model or self._settings.model)
        return ClioUsage(
            input_tokens=sum(i for i, _ in self._tokens.values()),
            output_tokens=sum(o for _, o in self._tokens.values()),
            cost_usd=sum(self._settings.cost_usd(model, i, o) for model, (i, o) in self._tokens.items()),
        )
