"""A ProactiveDocConfigPort for tests of the trigger and the starter: it answers a set config, or None."""

from typing import List, Optional, Tuple

from app.schemas.clio_proactive import ProactiveDocConfig


class FakeProactiveDocConfig:
    def __init__(self, config: Optional[ProactiveDocConfig] = None):
        self.config = config if config is not None else ProactiveDocConfig(
            agent_id="agent-1", provider="anthropic", model_config=None, open_per_person=3, expiry_minutes=30)
        self.calls: List[Tuple[str, str]] = []

    async def config_for(self, doc_id: str, project_id: str) -> Optional[ProactiveDocConfig]:
        self.calls.append((doc_id, project_id))
        return self.config
