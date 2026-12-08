"""Observe sessions (Hermes D-036, D-037): the feed mapping to Clio's observe types, and the session against an
in-test fake intent server on loopback (observe hello, snapshot and authored changes, idle close, the server's
stop, refusals). No live collab server."""

import asyncio
import logging

import pytest

from app.adapters.collab_intents import CollabIntentsClient
from app.adapters.collab_observe import CollabObserveClient, idle_seconds_from_env
from app.adapters.collab_observe_feed import batch_of, snapshot_of
from app.schemas import collab_errors as errors
from app.schemas.clio_observe import ObservedBatch, ObservedBlock, ObservedChange, ObservedSnapshot
from app.schemas.collab_doc_view import DocView
from tests.fake_collab_server import READY, FakeCollabServer

TOKEN = "agent-delegated-token"
OBSERVE_READY = {**READY, "observe": True, "actedFor": None, "checkpointVersionId": None}


def block(block_id, text, authors=(), **fields):
    return {"blockId": block_id, "hash": f"h-{block_id}-{len(text)}", "type": "paragraph", "text": text,
            "node": {"type": "paragraph"}, "parentId": None, "authors": list(authors), **fields}


SNAPSHOT = {"type": "snapshot", "seq": 0, "schemaVersion": 1,
            "blocks": [block("b1", "Alpha one", ["ana"]), block("b2", "Beta two", ["ana", "bo"]),
                       block("b3", "Gamma three")],
            "suggestions": [{"id": "s_1", "kind": "insert", "blockIds": ["b3"], "source": "agent"}], "notes": []}


def upsert(block_id, text, after, authors, by):
    return {"op": "upsert", **block(block_id, text, authors), "after": after, "by": list(by)}


def changes(seq, *blocks, suggestions=()):
    return {"type": "changes", "seq": seq, "origin": ["person"], "blocks": list(blocks),
            "suggestions": list(suggestions), "notes": []}


def view_after(*frames) -> DocView:
    view = DocView()
    view.apply_snapshot(frames[0])
    for frame in frames[1:]:
        assert view.apply_changes(frame)
    return view


# --- mapping ----------------------------------------------------------------------------------------------------

def test_a_snapshot_maps_every_block_with_its_authors_and_the_pending_blocks():
    snapshot = snapshot_of("doc-1", SNAPSHOT, view_after(SNAPSHOT))
    assert snapshot == ObservedSnapshot("doc-1", (
        ObservedBlock("b1", "Alpha one", "h-b1-9", frozenset({"ana"})),
        ObservedBlock("b2", "Beta two", "h-b2-8", frozenset({"ana", "bo"})),
        ObservedBlock("b3", "Gamma three", "h-b3-11", frozenset())), frozenset({"b3"}))


def test_a_change_gives_one_observed_change_per_person_in_by_with_authors_and_neighbours():
    frame = changes(1, upsert("b2", "Beta two, longer.", "b1", ["ana", "bo"], ["bo", "ana", "bo"]))
    batch = batch_of("doc-1", frame, view_after(SNAPSHOT, frame))
    common = dict(block_id="b2", text="Beta two, longer.", hash="h-b2-17", authors=frozenset({"ana", "bo"}),
                  neighbours=("b1", "b3"))
    assert batch == ObservedBatch("doc-1", (ObservedChange(by="bo", **common), ObservedChange(by="ana", **common)),
                                  frozenset({"b3"}))


def test_agent_only_upserts_and_deletes_are_not_changes():
    frame = changes(1, upsert("b2", "Beta by Clio", "b1", ["ana"], []), {"op": "delete", "blockId": "b3"})
    assert batch_of("doc-1", frame, view_after(SNAPSHOT, frame)) is None


def test_neighbours_skip_the_children_of_a_proposed_block_and_stop_at_the_doc_ends():
    child = {**block("c1", "proposed"), "parentId": "p1"}
    snapshot = {**SNAPSHOT, "blocks": [block("b1", "Alpha one"), child, block("b2", "Beta two")], "suggestions": []}
    first = changes(1, upsert("b1", "Alpha one!", None, ["ana"], ["ana"]))
    batch = batch_of("doc-1", first, view_after(snapshot, first))
    assert batch.changes[0].neighbours == ("b2",)
    assert batch.pending_block_ids == frozenset()


def test_the_pending_blocks_follow_the_suggestions_of_the_frame():
    frame = changes(1, upsert("b1", "Alpha one.", None, ["ana"], ["ana"]),
                    suggestions=[{"op": "delete", "id": "s_1"},
                                 {"op": "upsert", "id": "s_2", "kind": "insert", "blockIds": ["b1"]}])
    assert batch_of("doc-1", frame, view_after(SNAPSHOT, frame)).pending_block_ids == frozenset({"b1"})


def test_authors_that_are_not_user_ids_are_dropped():
    frame = changes(1, upsert("b1", "Alpha", None, ["ana", "", 7, None], ["ana", 3]))
    batch = batch_of("doc-1", frame, view_after(SNAPSHOT, frame))
    assert [(c.by, c.authors) for c in batch.changes] == [("ana", frozenset({"ana"}))]


@pytest.mark.parametrize("value, expected", [(None, 60.0), ("5", 5.0), ("0", 60.0), ("-1", 60.0), ("x", 60.0),
                                             ("inf", 60.0)])
def test_the_idle_window_comes_from_env(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("CLIO_OBSERVE_IDLE_SECONDS", raising=False)
    else:
        monkeypatch.setenv("CLIO_OBSERVE_IDLE_SECONDS", value)
    assert idle_seconds_from_env() == expected


# --- sessions ---------------------------------------------------------------------------------------------------

def run(coro):
    return asyncio.run(coro)


async def token_source(agent_id):
    assert agent_id == "agent-clio"
    return TOKEN


async def observe(server, idle_seconds=30.0):
    intents = CollabIntentsClient(server.url, token_source, hello_timeout=5.0)
    client = CollabObserveClient(intents, idle_seconds)
    try:
        return intents, await client.observe("doc-1", "agent-clio")
    except BaseException:
        await intents.aclose()
        raise


async def collect(feed, timeout=5.0):
    events = []

    async def read():
        async for event in feed.events():
            events.append(event)

    await asyncio.wait_for(read(), timeout)
    return events


async def answer_stop(peer):
    """Reads frames until `stop`, then answers it as the server does and closes."""
    while True:
        frame = await peer.receive(timeout=10.0)
        if frame is None:
            return
        if frame.get("type") == "stop":
            await peer.ok(frame["ref"])
            await peer.send({"type": "stopped", "reason": frame["reason"]})
            await peer.close(1000, "stopped")
            return


def test_observe_says_hello_without_a_request_and_hands_on_the_snapshot_and_authored_changes():
    edit = changes(1, upsert("b1", "Alpha one, more.", None, ["ana"], ["ana"]))

    async def script(peer):
        await peer.receive()
        await peer.send(OBSERVE_READY)
        await peer.send(SNAPSHOT)
        await peer.send(edit)
        await peer.send(changes(2, upsert("b2", "Beta by an agent", "b1", ["ana", "bo"], [])))
        await peer.send({"type": "stopped", "reason": "unloaded"})
        await peer.close(1000, "unloaded")

    async def main():
        async with FakeCollabServer(script) as server:
            intents, feed = await observe(server)
            try:
                events = await collect(feed)
            finally:
                await intents.aclose()
            hello = server.peers[0].received[0]
        assert hello == {"type": "hello", "protocolVersion": 1, "schemaVersion": 1, "observe": True,
                         "docId": "doc-1", "token": TOKEN}
        assert "requestId" not in hello
        assert isinstance(events[0], ObservedSnapshot) and len(events[0].blocks) == 3
        assert len(events) == 2 and [(c.block_id, c.by) for c in events[1].changes] == [("b1", "ana")]
        assert feed.closed and feed.end_reason == "unloaded"
        assert [event async for event in feed.events()] == []  # ended stays ended

    run(main())


def test_the_session_stops_after_the_idle_window_without_peoples_edits():
    async def script(peer):
        await peer.receive()
        await peer.send(OBSERVE_READY)
        await peer.send(SNAPSHOT)
        await asyncio.sleep(0.1)
        await peer.send(changes(1, upsert("b1", "Alpha one, more.", None, ["ana"], ["ana"])))
        await answer_stop(peer)

    async def main():
        async with FakeCollabServer(script) as server:
            intents, feed = await observe(server, idle_seconds=0.4)
            try:
                started = asyncio.get_running_loop().time()
                events = await collect(feed)
                elapsed = asyncio.get_running_loop().time() - started
            finally:
                await intents.aclose()
            frames = [frame["type"] for frame in server.peers[0].received]
        assert len(events) == 2
        assert feed.end_reason == "idle"
        assert frames == ["hello", "stop"] and server.peers[0].received[1]["reason"] == "done"
        assert elapsed >= 0.45  # the edit at 0.1 s restarted the window

    run(main())


def test_stop_ends_the_session_and_the_events():
    async def script(peer):
        await peer.receive()
        await peer.send(OBSERVE_READY)
        await peer.send(SNAPSHOT)
        await answer_stop(peer)

    async def main():
        async with FakeCollabServer(script) as server:
            intents, feed = await observe(server)
            try:
                await feed.stop()
                events = await collect(feed)
                await feed.stop()  # a second stop does nothing
            finally:
                await intents.aclose()
        assert feed.closed and feed.end_reason == "stopped"
        assert len(events) == 1

    run(main())


@pytest.mark.parametrize("code, close_code, error", [
    ("ai_mode", 4403, errors.AiModeRefused), ("no_writer", 4403, errors.NoWriter),
    ("too_many_sessions", 4429, errors.TooManySessions)])
def test_a_refused_observe_raises_its_typed_error(code, close_code, error):
    async def script(peer):
        await peer.receive()
        await peer.error(code, details={"aiMode": "asked"} if code == "ai_mode" else None)
        await peer.close(close_code)

    async def main():
        async with FakeCollabServer(script) as server:
            with pytest.raises(error) as raised:
                await observe(server)
        assert raised.value.close_code == close_code
        if code == "ai_mode":
            assert raised.value.ai_mode == "asked"

    run(main())


def test_a_socket_closed_without_stopped_ends_as_closed():
    async def script(peer):
        await peer.receive()
        await peer.send(OBSERVE_READY)
        await peer.send(SNAPSHOT)
        await peer.close(1011)

    async def main():
        async with FakeCollabServer(script) as server:
            intents, feed = await observe(server)
            try:
                await collect(feed)
            finally:
                await intents.aclose()
        assert feed.end_reason == "closed"

    run(main())


def test_logs_hold_no_token_or_content(caplog):
    async def script(peer):
        await peer.receive()
        await peer.send(OBSERVE_READY)
        await peer.send(SNAPSHOT)
        await peer.send({"type": "stopped", "reason": "unloaded"})
        await peer.close(1000)

    async def main():
        async with FakeCollabServer(script) as server:
            intents, feed = await observe(server)
            try:
                await collect(feed)
            finally:
                await intents.aclose()

    with caplog.at_level(logging.DEBUG, logger="app.adapters"):
        run(main())
    assert TOKEN not in caplog.text and "Alpha one" not in caplog.text
    assert "observe session sess-1" in caplog.text


def test_malformed_blocks_are_skipped_not_fatal():
    snapshot = {**SNAPSHOT, "blocks": [block("b1", "Alpha one", ["ana"]), "junk", {"text": "no id"},
                                       {"blockId": 7}]}
    assert [b.block_id for b in snapshot_of("doc-1", snapshot, DocView()).blocks] == ["b1"]
    frame = {"type": "changes", "seq": 1, "blocks": ["junk", {"op": "upsert", "by": ["ana"]}]}
    assert batch_of("doc-1", frame, DocView()) is None
    assert batch_of("doc-1", {"type": "changes", "blocks": "junk"}, DocView()) is None


@pytest.mark.parametrize("idle_seconds", [0, -1, float("nan"), float("inf")])
def test_the_client_refuses_an_idle_window_that_is_not_positive(idle_seconds):
    with pytest.raises(ValueError):
        CollabObserveClient(CollabIntentsClient("http://collab.test", token_source), idle_seconds)


def test_a_server_stopped_reason_becomes_the_end_reason():
    async def script(peer):
        await peer.receive()
        await peer.send(OBSERVE_READY)
        await peer.send(SNAPSHOT)
        await peer.send({"type": "stopped", "reason": "ai_mode"})
        await peer.close(1000, "stopped")

    async def main():
        async with FakeCollabServer(script) as server:
            intents, feed = await observe(server)
            try:
                await collect(feed)
            finally:
                await intents.aclose()
        assert feed.end_reason == "ai_mode"

    run(main())


def test_stop_racing_the_idle_close_sends_one_stop():
    async def script(peer):
        await peer.receive()
        await peer.send(OBSERVE_READY)
        await peer.send(SNAPSHOT)
        await asyncio.sleep(0.2)
        await answer_stop(peer)

    async def main():
        async with FakeCollabServer(script) as server:
            intents, feed = await observe(server, idle_seconds=0.05)
            try:
                await asyncio.sleep(0.1)  # the idle close has sent its stop and waits for the answer
                await feed.stop()
                await collect(feed)
            finally:
                await intents.aclose()
            frames = [frame["type"] for frame in server.peers[0].received]
        assert frames == ["hello", "stop"]
        assert feed.end_reason == "idle"

    run(main())
