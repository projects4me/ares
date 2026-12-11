"""Proactive mode is off without the Clio runner or collab; on, it is wired to the runner and the shared ledger."""

import asyncio

from app.factories.clio_proactive_factory import ClioProactiveFactory
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_trigger import ClioProactiveTrigger
from app.services.clio_runner import ClioRunner


async def _noop(*args, **kwargs):
    return None


def test_off_without_the_clio_runner(monkeypatch):
    monkeypatch.setenv("COLLAB_URL", "ws://collab:1234")
    assert ClioProactiveFactory.create_trigger(None, ProactiveLedger()) is None


def test_off_without_collab(monkeypatch):
    monkeypatch.delenv("COLLAB_URL", raising=False)
    assert ClioProactiveFactory.create_trigger(ClioRunner(_noop, 1, 1), ProactiveLedger()) is None


def test_on_with_runner_and_collab(monkeypatch):
    for name, value in {"COLLAB_URL": "ws://collab:1234", "GAIA_URL": "http://gaia", "GAIA_CLIENT_ID": "ares",
                        "GAIA_CLIENT_SECRET": "s", "MNEMOSYNE_URL": "http://mnemosyne"}.items():
        monkeypatch.setenv(name, value)

    async def scenario():
        trigger = ClioProactiveFactory.create_trigger(ClioRunner(_noop, 1, 1), ProactiveLedger())
        assert isinstance(trigger, ClioProactiveTrigger)
        await trigger.stop()

    asyncio.run(scenario())


def test_off_when_a_gateway_cannot_be_built(monkeypatch):
    monkeypatch.setenv("COLLAB_URL", "ws://collab:1234")

    def broken(*args, **kwargs):
        raise ValueError("bad setting")

    monkeypatch.setattr("app.factories.clio_proactive_factory.GaiaDocAIClient.from_env", broken)

    async def scenario():
        assert ClioProactiveFactory.create_trigger(ClioRunner(_noop, 1, 1), ProactiveLedger()) is None

    asyncio.run(scenario())
