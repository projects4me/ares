"""The collab watch gateway (Hermes D-035) against an in-test fake intent server on loopback: the `watch` frame with
a fresh service token, activity pings, refusals, and the reconnect loop with backoff. No live collab server."""

import asyncio
import logging

from app.adapters.collab_watch import CollabWatch
from app.schemas.clio_observe import ActivityPing
from tests.fake_collab_server import FakeCollabServer

ACTIVITY = {"type": "activity", "docId": "doc-1", "projectId": "project-1", "aiMode": "mine", "by": ["ana"],
            "at": "2026-12-08T10:00:02.000Z"}


def run(coro):
    return asyncio.run(coro)


class Tokens:
    def __init__(self):
        self.issued = 0
        self.invalidated = []

    async def token(self) -> str:
        self.issued += 1
        return f"service-token-{self.issued}"

    async def invalidate(self, token: str) -> None:
        self.invalidated.append(token)


class Sleeps:
    def __init__(self):
        self.delays = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)
        await asyncio.sleep(0)


async def take(watch: CollabWatch, count: int, timeout: float = 5.0):
    pings = []

    async def collect():
        async for ping in watch.pings():
            pings.append(ping)
            if len(pings) == count:
                return

    try:
        await asyncio.wait_for(collect(), timeout)
    finally:
        await watch.aclose()
    return pings


async def watching(peer, watch_id="w_1"):
    frame = await peer.receive()
    await peer.send({"type": "watching", "watchId": watch_id, "activityIntervalMs": 2000})
    return frame


def test_watch_sends_a_fresh_service_token_and_yields_activity_pings():
    async def script(peer):
        await watching(peer)
        await peer.send(ACTIVITY)
        await peer.send({**ACTIVITY, "docId": "doc-2", "aiMode": "everywhere", "by": ["ana", "bo", "ana"]})
        await peer.drain()

    async def main():
        tokens = Tokens()
        async with FakeCollabServer(script) as server:
            pings = await take(CollabWatch(server.url, tokens, sleep=Sleeps()), 2)
            first = server.peers[0].received[0]
        assert first == {"type": "watch", "protocolVersion": 1, "token": "service-token-1"}
        assert server.paths == ["/intents"]
        assert pings == [ActivityPing("doc-1", "project-1", "mine", ("ana",), "2026-12-08T10:00:02.000Z"),
                         ActivityPing("doc-2", "project-1", "everywhere", ("ana", "bo"), "2026-12-08T10:00:02.000Z")]

    run(main())


def test_frames_that_are_not_proactive_activity_are_skipped():
    async def script(peer):
        await watching(peer)
        await peer.send({**ACTIVITY, "aiMode": "asked"})
        await peer.send({**ACTIVITY, "docId": None})
        await peer.send({"type": "error", "code": "forbidden", "ref": "r1"})
        await peer.ws.send_str("not json")
        await peer.send({**ACTIVITY, "docId": "doc-9"})
        await peer.drain()

    async def main():
        async with FakeCollabServer(script) as server:
            pings = await take(CollabWatch(server.url, Tokens(), sleep=Sleeps()), 1)
        assert [ping.doc_id for ping in pings] == ["doc-9"]

    run(main())


def test_the_watch_reconnects_with_a_new_token_after_the_server_closes():
    async def script(peer):
        await watching(peer, f"w_{len(server.peers)}")
        await peer.send({**ACTIVITY, "docId": f"doc-{len(server.peers)}"})
        if len(server.peers) == 1:
            await peer.send({"type": "stopped", "reason": "disconnected"})
            await peer.close(1001)
            return
        await peer.drain()

    async def main():
        nonlocal server
        tokens, sleeps = Tokens(), Sleeps()
        async with FakeCollabServer(script) as server:
            pings = await take(CollabWatch(server.url, tokens, sleep=sleeps), 2)
            frames = [peer.received[0]["token"] for peer in server.peers]
        assert [ping.doc_id for ping in pings] == ["doc-1", "doc-2"]
        assert frames == ["service-token-1", "service-token-2"]
        assert len(sleeps.delays) == 1 and 0.5 <= sleeps.delays[0] <= 2.0  # one failure: 2 s with jitter
        assert tokens.invalidated == []

    server = None
    run(main())


def test_a_refused_token_is_invalidated_and_the_backoff_grows_until_a_watch_opens():
    async def script(peer):
        await peer.receive()
        if len(server.peers) < 3:
            await peer.error("unauthenticated")
            await peer.close(4401)
            return
        await peer.send({"type": "watching", "watchId": "w_3", "activityIntervalMs": 2000})
        await peer.send(ACTIVITY)
        await peer.drain()

    async def main():
        nonlocal server
        tokens, sleeps = Tokens(), Sleeps()
        async with FakeCollabServer(script) as server:
            pings = await take(CollabWatch(server.url, tokens, sleep=sleeps, backoff_min=1.0, backoff_max=60.0), 1)
        assert len(pings) == 1
        assert tokens.invalidated == ["service-token-1", "service-token-2"]
        assert len(sleeps.delays) == 2
        assert 1.0 <= sleeps.delays[0] <= 2.0 and 2.0 <= sleeps.delays[1] <= 4.0

    server = None
    run(main())


def test_an_unreachable_server_and_a_failing_sign_in_back_off_without_raising():
    class FailingTokens(Tokens):
        async def token(self) -> str:
            self.issued += 1
            if self.issued == 1:
                raise RuntimeError("gaia down")
            return await super().token()

    async def main():
        sleeps = Sleeps()
        watch = CollabWatch("ws://127.0.0.1:9", FailingTokens(), sleep=sleeps, backoff_max=8.0)

        async def three_failures():
            async for _ in watch.pings():
                pass

        task = asyncio.create_task(three_failures())
        while len(sleeps.delays) < 3:
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await watch.aclose()
        assert sleeps.delays[2] <= 8.0

    run(main())


def test_a_watch_that_stayed_up_resets_the_backoff():
    times = iter([0.0, 100.0, 100.0, 101.0])

    async def script(peer):
        await watching(peer)
        await peer.send(ACTIVITY)
        if len(server.peers) == 1:
            await peer.close(1001)
            return
        await peer.drain()

    async def main():
        nonlocal server
        sleeps = Sleeps()
        async with FakeCollabServer(script) as server:
            await take(CollabWatch(server.url, Tokens(), sleep=sleeps, clock=lambda: next(times)), 2)
        assert 0.5 <= sleeps.delays[0] <= 1.0  # no failure counted: the minimum delay

    server = None
    run(main())


def test_logs_hold_no_token(caplog):
    async def script(peer):
        await watching(peer)
        await peer.send(ACTIVITY)
        await peer.drain()

    async def main():
        async with FakeCollabServer(script) as server:
            await take(CollabWatch(server.url, Tokens(), sleep=Sleeps()), 1)

    with caplog.at_level(logging.DEBUG, logger="app.adapters.collab_watch"):
        run(main())
    assert "service-token" not in caplog.text
    assert "w_1" in caplog.text
