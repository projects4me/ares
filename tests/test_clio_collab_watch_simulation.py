"""
The watch and observe gateways against the real collab server with a person typing (the Hermes simulation harness
in serve mode, tests/collab_sim.py): an activity ping on a person's edit, authored changes on an observe session,
and the idle close. Skipped unless COLLAB_SIM_DIR names the hermes `collab` folder and its harness lets a scenario
set the doc's `aiMode` (a watch hears, and an observe session opens, only in `mine` or `everywhere`). The watch
uses the harness's agent token: the server lets any token that may list docs watch (Hermes D-035). Reconnects are
covered against the in-test fake server (tests/test_collab_watch.py). No tokens or doc content are logged.
"""

import asyncio
import time

import pytest

from app.adapters.collab_intents import CollabIntentsClient
from app.adapters.collab_observe import CollabObserveClient
from app.adapters.collab_watch import CollabWatch
from app.schemas import collab_errors as errors
from app.schemas.clio_observe import ObservedBatch
from tests.collab_sim import AGENT_ID, SimServer, sim_dir, sim_supports, skip_reason

if sim_dir() is None:
    pytest.skip(skip_reason(), allow_module_level=True)
if not sim_supports("aiMode"):
    pytest.skip("the hermes sim:serve harness cannot set the doc's aiMode yet (scenario `aiMode`)",
                allow_module_level=True)

EDIT = " And a second sentence that ana adds."


def scenario(ai_mode: str = "mine", end_ms: int = 20000) -> dict:
    return {"endAtMs": end_ms, "aiMode": ai_mode, "people": [{"name": "ana"}],
            "steps": [{"at": 0, "person": "ana", "do": "connect"},
                      {"at": 150, "person": "ana", "do": "type", "text": "Alpha one."},
                      {"at": 2500, "person": "ana", "do": "type", "text": EDIT}]}


class SimTokens:
    def __init__(self, token: str):
        self._token = token

    async def token(self) -> str:
        return self._token

    async def invalidate(self, token: str) -> None:
        pass


async def open_observer(sim: SimServer, idle_seconds: float = 30.0):
    async def token(agent_id: str) -> str:
        return sim.token

    intents = CollabIntentsClient(sim.url, token, hello_timeout=10.0)
    client = CollabObserveClient(intents, idle_seconds)
    deadline = time.monotonic() + 10.0
    while True:
        try:
            return intents, await client.observe(sim.doc_id, AGENT_ID)
        except (errors.NoWriter, errors.SessionClosed) as refusal:
            no_writer = isinstance(refusal, errors.NoWriter) or isinstance(getattr(refusal, "cause", None),
                                                                           errors.NoWriter)
            if not no_writer or time.monotonic() > deadline:
                await intents.aclose()
                raise
            await asyncio.sleep(0.1)


def run(coro):
    return asyncio.run(coro)


def test_a_person_s_edit_pings_the_watch():
    async def main():
        async with SimServer(scenario()) as sim:
            watch = CollabWatch(sim.url, SimTokens(sim.token))
            try:
                pings = watch.pings()
                ping = await asyncio.wait_for(pings.__anext__(), 15.0)
                await pings.aclose()
            finally:
                await watch.aclose()
        assert ping.doc_id == sim.doc_id and ping.ai_mode == "mine" and "ana" in ping.by

    run(main())


def test_an_observe_session_hands_on_ana_s_authored_change():
    async def main():
        async with SimServer(scenario()) as sim:
            intents, feed = await open_observer(sim)
            try:
                async def first_edit():
                    async for event in feed.events():
                        if isinstance(event, ObservedBatch) and any(EDIT.strip() in c.text for c in event.changes):
                            return event

                batch = await asyncio.wait_for(first_edit(), 15.0)
                await feed.stop()
            finally:
                await intents.aclose()
        change = next(c for c in batch.changes if EDIT.strip() in c.text)
        assert change.by == "ana" and "ana" in change.authors

    run(main())


def test_an_observe_session_closes_after_the_idle_window():
    async def main():
        async with SimServer(scenario(end_ms=15000)) as sim:
            intents, feed = await open_observer(sim, idle_seconds=1.0)
            try:
                async def drain():
                    async for _ in feed.events():
                        pass

                await asyncio.wait_for(drain(), 12.0)
            finally:
                await intents.aclose()
        assert feed.end_reason == "idle"

    run(main())


def test_an_observe_session_on_an_asked_doc_is_refused_with_ai_mode():
    async def main():
        async with SimServer(scenario(ai_mode="asked")) as sim:
            with pytest.raises((errors.AiModeRefused, errors.SessionClosed)) as raised:
                await open_observer(sim)
        refusal = raised.value
        cause = refusal if isinstance(refusal, errors.AiModeRefused) else refusal.cause
        assert isinstance(cause, errors.AiModeRefused)

    run(main())
