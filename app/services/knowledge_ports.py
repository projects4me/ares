"""
The port Clio uses for workspace knowledge, so services never import the Mnemosyne gateway
(adapters.mnemosyne_client.MnemosyneClient).

Every call names the person the agent acts for (`acted_for`): there is no call without it, so
Mnemosyne can drop what that person cannot see (Clio D-005). A call never raises; a failure
comes back as Unavailable.
"""

from typing import Optional, Protocol

from app.schemas.knowledge import FactsAnswer, LearnAnswer, ValidateAnswer


class KnowledgeSource(Protocol):
    async def facts(self, subject: str, acted_for: str, agent_id: str,
                    repository: Optional[str] = None) -> FactsAnswer:
        """GET /facts as the agent, for the person it acts for."""

    async def validate(self, draft: str, acted_for: str, agent_id: str, subject: Optional[str] = None,
                       repository: Optional[str] = None) -> ValidateAnswer:
        """POST /validate as the agent, for the person it acts for."""


class OutcomeSink(Protocol):
    async def learn(self, payload: dict, agent_id: str) -> LearnAnswer:
        """POST /learn as the agent: the outcome of one suggestion. Never raises."""
