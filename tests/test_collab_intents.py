"""The collab intents gateway against an in-test fake intent server on loopback: hello, feed, requests by ref,
typed errors, stream pacing, events, stop and close. No live collab server or model is called."""

import asyncio
import logging

import pytest

from app.adapters.collab_intents import CollabIntentsClient
from app.schemas import collab_errors as errors
from app.schemas.collab_intents import (
    Closed, DeleteBlocks, InsertBlocks, LeaseEnded, Limits, Quote, ReadEntry, ReplaceBlocks, ReplaceText, Stopped,
    SuggestionDecided,
)
from tests.fake_collab_server import BLOCK_A, BLOCK_B, READY, SNAPSHOT, FakeCollabServer

TOKEN = "agent-secret-token"
PARAGRAPH = [{"type": "paragraph", "content": [{"type": "text", "text": "private doc words"}]}]


def run(coro):
    return asyncio.run(coro)


async def token_source(agent_id):
    assert agent_id == "agent-clio"
    return TOKEN


async def open_session(server, **kwargs):
    client = CollabIntentsClient(server.url, token_source, **kwargs)
    try:
        return client, await client.open("doc-1", "req-1", "agent-clio")
    except BaseException:
        await client.aclose()
        raise


async def with_session(script, body, **kwargs):
    """Runs body(session, server) against a server running script; closes everything after."""
    async with FakeCollabServer(script) as server:
        client, session = await open_session(server, **kwargs)
        try:
            return await body(session, server)
        finally:
            await session.aclose()
            await client.aclose()


# --- hello ----------------------------------------------------------------------------------------------------

def test_hello_sends_the_agent_token_and_ids_without_origin_and_reads_ready_and_snapshot():
    async def script(peer):
        await peer.open_session()
        await peer.drain()

    async def body(session, server):
        peer = server.peers[0]
        assert server.paths == ["/intents"]
        assert "Origin" not in peer.headers
        assert peer.received[0] == {"type": "hello", "protocolVersion": 1, "schemaVersion": 1, "docId": "doc-1",
                                    "requestId": "req-1", "token": TOKEN}
        assert session.ready.session_id == "sess-1" and session.ready.acted_for == "user-7"
        assert session.ready.checkpoint_version_id == "ver-3"
        assert session.ready.limits == Limits.from_frame(READY["limits"])
        assert [block.block_id for block in session.view.blocks] == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]
        assert session.view.read_set(["bbbbbbbbbbbb"]) == [ReadEntry("bbbbbbbbbbbb", "h-b1")]
        assert session.view.seq == 0 and session.view.in_sync

    run(with_session(script, body))


@pytest.mark.parametrize("code, close_code, error", [
    ("bad_message", 4400, errors.BadMessage),
    ("unauthenticated", 4401, errors.Unauthenticated),
    ("forbidden", 4403, errors.Forbidden),
    ("request_mismatch", 4403, errors.RequestMismatch),
    ("doc_locked", 4403, errors.DocLocked),
    ("no_writer", 4403, errors.NoWriter),
    ("protocol_version", 4409, errors.ProtocolVersionMismatch),
    ("schema_version", 4409, errors.SchemaVersionMismatch),
    ("too_many_sessions", 4429, errors.TooManySessions),
    ("checkpoint_failed", 4503, errors.CheckpointFailed),
    ("internal", 1011, errors.InternalError),
])
def test_a_refused_hello_raises_its_typed_error_with_the_close_code(code, close_code, error):
    async def script(peer):
        await peer.receive()
        await peer.error(code)
        await peer.close(close_code, code)

    async def main():
        async with FakeCollabServer(script) as server:
            with pytest.raises(error) as raised:
                await open_session(server)
            assert raised.value.code == code and raised.value.close_code == close_code

    run(main())


@pytest.mark.parametrize("close_code, error", [(4401, errors.Unauthenticated), (4400, errors.BadMessage),
                                               (4503, errors.CheckpointFailed), (1009, errors.TooLarge)])
def test_a_close_without_an_error_frame_raises_the_error_its_code_stands_for(close_code, error):
    async def script(peer):
        await peer.receive()
        await peer.close(close_code, "hello timeout")

    async def main():
        async with FakeCollabServer(script) as server:
            with pytest.raises(error) as raised:
                await open_session(server)
            assert raised.value.close_code == close_code

    run(main())


def test_no_ready_in_time_closes_and_raises_session_closed():
    async def script(peer):
        await peer.receive()
        await peer.drain()

    async def main():
        async with FakeCollabServer(script) as server:
            with pytest.raises(errors.SessionClosed):
                await open_session(server, hello_timeout=0.2)

    run(main())


def test_an_unreachable_server_raises_session_closed():
    async def main():
        client = CollabIntentsClient("ws://127.0.0.1:9", token_source)
        try:
            with pytest.raises(errors.SessionClosed):
                await client.open("doc-1", "req-1", "agent-clio")
        finally:
            await client.aclose()

    run(main())


# --- feed -----------------------------------------------------------------------------------------------------

BLOCK_C = {"blockId": "cccccccccccc", "hash": "h-c1", "type": "paragraph", "text": "New",
           "node": {"type": "paragraph"}, "parentId": None}


def test_changes_upsert_move_and_delete_blocks_suggestions_and_notes_and_wake_waiters():
    release = asyncio.Event()

    async def script(peer):
        await peer.open_session()
        await release.wait()
        await peer.send({"type": "changes", "seq": 1, "origin": ["person"],
                         "blocks": [{**BLOCK_C, "op": "upsert", "after": None},
                                    {**BLOCK_A, "hash": "h-a2", "text": "Contacts were", "op": "upsert",
                                     "after": "bbbbbbbbbbbb"}],
                         "suggestions": [{"op": "upsert", "id": "s_1", "kind": "insert", "blockIds": ["bbbbbbbbbbbb"]}],
                         "notes": [{"op": "upsert", "id": "n_1", "blockId": "aaaaaaaaaaaa", "state": "open"}]})
        await peer.send({"type": "changes", "seq": 2, "origin": ["self"],
                         "blocks": [{"op": "delete", "blockId": "bbbbbbbbbbbb"}],
                         "suggestions": [{"op": "delete", "id": "s_1"}], "notes": []})
        await peer.drain()

    async def body(session, server):
        waiting = asyncio.create_task(session.wait_for_update(timeout=5))
        await asyncio.sleep(0)
        release.set()
        assert await waiting >= 1
        assert await session.wait_for_update(after_seq=1, timeout=5) == 2
        view = session.view
        assert [block.block_id for block in view.blocks] == ["cccccccccccc", "aaaaaaaaaaaa"]
        assert view.block("aaaaaaaaaaaa").hash == "h-a2" and view.block("aaaaaaaaaaaa").text == "Contacts were"
        assert view.suggestions == []
        assert view.notes == [{"id": "n_1", "blockId": "aaaaaaaaaaaa", "state": "open"}]

    run(with_session(script, body))


def test_a_seq_gap_leaves_the_view_out_of_sync_until_a_snapshot():
    async def script(peer):
        await peer.open_session()
        await peer.send({"type": "changes", "seq": 3, "origin": ["person"],
                         "blocks": [{"op": "delete", "blockId": "aaaaaaaaaaaa"}], "suggestions": [], "notes": []})
        await peer.send({"type": "changes", "seq": 4, "origin": ["person"],
                         "blocks": [{"op": "delete", "blockId": "bbbbbbbbbbbb"}], "suggestions": [], "notes": []})
        await asyncio.sleep(0.1)
        await peer.send({**SNAPSHOT, "seq": 5, "blocks": [BLOCK_B]})
        await peer.drain()

    async def body(session, server):
        assert await session.wait_for_update(after_seq=0, timeout=5) == 5
        assert session.view.in_sync
        assert [block.block_id for block in session.view.blocks] == ["bbbbbbbbbbbb"]

    run(with_session(script, body))


def test_wait_for_update_raises_session_closed_when_the_session_closes():
    async def script(peer):
        await peer.open_session()
        await asyncio.sleep(0.1)
        await peer.close(4403, "access ended")

    async def body(session, server):
        with pytest.raises(errors.SessionClosed):
            await session.wait_for_update(timeout=5)

    run(with_session(script, body))


# --- requests ---------------------------------------------------------------------------------------------------

def test_answers_are_matched_by_ref_whatever_their_order():
    async def script(peer):
        await peer.open_session()
        first = await peer.receive()
        second = await peer.receive()
        await peer.ok(second["ref"], noteId="n_second")
        await peer.ok(first["ref"], noteId="n_first")
        await peer.drain()

    async def body(session, server):
        read = session.view.read_set(["aaaaaaaaaaaa"])
        first = asyncio.create_task(session.note(read, "aaaaaaaaaaaa", "first"))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(session.note(read, "aaaaaaaaaaaa", "second"))
        assert await first == "n_first" and await second == "n_second"
        refs = [frame["ref"] for frame in server.peers[0].received[1:]]
        assert len(set(refs)) == 2

    run(with_session(script, body))


def test_propose_sends_all_four_ops_with_the_read_set_and_returns_the_ids():
    async def script(peer):
        await peer.open_session()
        frame = await peer.receive()
        await peer.ok(frame["ref"], suggestionIds=["s_1", "s_2", "s_3", "s_4"], blockIds=["k1", "k2", "k3", "k4"])
        await peer.drain()

    async def body(session, server):
        read = session.view.read_set(["aaaaaaaaaaaa", "bbbbbbbbbbbb"])
        proposed = await session.propose(read, [
            InsertBlocks("aaaaaaaaaaaa", PARAGRAPH),
            ReplaceText("aaaaaaaaaaaa", 0, 8, "People"),
            DeleteBlocks(["bbbbbbbbbbbb"]),
            ReplaceBlocks(["bbbbbbbbbbbb"], PARAGRAPH),
        ], reason="Adds the fields")
        assert proposed.suggestion_ids == ["s_1", "s_2", "s_3", "s_4"] and proposed.block_ids == ["k1", "k2", "k3", "k4"]
        frame = server.peers[0].received[1]
        assert frame["type"] == "propose" and frame["reason"] == "Adds the fields"
        assert frame["readSet"] == [{"blockId": "aaaaaaaaaaaa", "hash": "h-a1"}, {"blockId": "bbbbbbbbbbbb", "hash": "h-b1"}]
        assert frame["changes"] == [
            {"op": "insertBlocks", "after": "aaaaaaaaaaaa", "content": PARAGRAPH},
            {"op": "replaceText", "blockId": "aaaaaaaaaaaa", "from": 0, "to": 8, "text": "People"},
            {"op": "deleteBlocks", "blockIds": ["bbbbbbbbbbbb"]},
            {"op": "replaceBlocks", "blockIds": ["bbbbbbbbbbbb"], "content": PARAGRAPH},
        ]

    run(with_session(script, body))


def test_note_and_lease_send_their_fields_and_return_the_ids():
    async def script(peer):
        await peer.open_session()
        note = await peer.receive()
        await peer.ok(note["ref"], noteId="n_abc")
        lease = await peer.receive()
        await peer.ok(lease["ref"], leaseId="l_1", editsLeft=5)
        release = await peer.receive()
        await peer.ok(release["ref"])
        await peer.drain()

    async def body(session, server):
        read = session.view.read_set(["aaaaaaaaaaaa"])
        assert await session.note(read, "aaaaaaaaaaaa", "Contradicts Access", Quote(0, 8), "warning") == "n_abc"
        granted = await session.lease(read, ["aaaaaaaaaaaa"])
        assert granted.lease_id == "l_1" and granted.edits_left == 5
        await session.lease_release("l_1")
        note, lease, release = server.peers[0].received[1:]
        assert {k: v for k, v in note.items() if k != "ref"} == {
            "type": "note", "readSet": [{"blockId": "aaaaaaaaaaaa", "hash": "h-a1"}], "blockId": "aaaaaaaaaaaa",
            "text": "Contradicts Access", "quote": {"from": 0, "to": 8}, "severity": "warning"}
        assert lease["blockIds"] == ["aaaaaaaaaaaa"] and release["leaseId"] == "l_1"

    run(with_session(script, body))


@pytest.mark.parametrize("code, error, details, check", [
    ("bad_message", errors.BadMessage, None, None),
    ("stale", errors.Stale, {"changed": ["aaaaaaaaaaaa"]}, lambda e: e.changed == ["aaaaaaaaaaaa"]),
    ("unknown_block", errors.UnknownBlock, None, None),
    ("conflict", errors.Conflict, {"suggestionId": "s_9"}, lambda e: e.suggestion_id == "s_9"),
    ("lease_conflict", errors.LeaseConflict, {"heldBy": "sess-2"}, lambda e: e.held_by == "sess-2"),
    ("invalid_content", errors.InvalidContent, {"error": "bad node"}, None),
    ("too_large", errors.TooLarge, None, None),
    ("too_many_pending", errors.TooManyPending, None, None),
    ("rate_limited", errors.RateLimited, {"retryAfterMs": 150}, lambda e: e.retry_after_ms == 150),
    ("not_found", errors.NotFound, {"streamId": "w1"}, None),
    ("no_writer", errors.NoWriter, None, None),
    ("internal", errors.InternalError, None, None),
])
def test_an_error_answer_raises_its_typed_error_and_the_session_stays_open(code, error, details, check):
    async def script(peer):
        await peer.open_session()
        frame = await peer.receive()
        await peer.error(code, frame["ref"], details)
        frame = await peer.receive()
        await peer.ok(frame["ref"], noteId="n_ok")
        await peer.drain()

    async def body(session, server):
        read = session.view.read_set(["aaaaaaaaaaaa"])
        with pytest.raises(error) as raised:
            await session.propose(read, [ReplaceText("aaaaaaaaaaaa", 0, 1, "x")])
        assert raised.value.close_code is None
        if check:
            assert check(raised.value)
        assert await session.note(read, "aaaaaaaaaaaa", "still open") == "n_ok"

    run(with_session(script, body))


def test_ready_limits_refuse_before_sending():
    small = {**READY, "limits": {**READY["limits"], "maxFrameBytes": 400, "maxChangesPerPropose": 1,
                                 "maxOpenStreams": 1, "maxLeases": 2}}

    async def script(peer):
        await peer.open_session(ready=small)
        while (frame := await peer.receive(timeout=10.0)) is not None:
            if frame["type"] == "stream.start":
                await peer.ok(frame["ref"], suggestionIds=["s_1"], blockIds=["k_1"], leaseId="l_s")
            elif frame["type"] == "lease":
                await peer.ok(frame["ref"], leaseId="l_1", editsLeft=5)

    async def body(session, server):
        read = session.view.read_set(["aaaaaaaaaaaa"])
        with pytest.raises(errors.TooLarge):
            await session.propose(read, [DeleteBlocks(["aaaaaaaaaaaa"]), DeleteBlocks(["bbbbbbbbbbbb"])])
        with pytest.raises(errors.TooLarge):
            await session.note(read, "aaaaaaaaaaaa", "x" * 500)
        await session.stream_start("w1", read, "aaaaaaaaaaaa")
        with pytest.raises(errors.TooManyPending):
            await session.stream_start("w2", read, "aaaaaaaaaaaa")
        await session.lease(read, ["aaaaaaaaaaaa"])
        with pytest.raises(errors.TooManyPending):
            await session.lease(read, ["bbbbbbbbbbbb"])
        assert [frame["type"] for frame in server.peers[0].received[1:]] == ["stream.start", "lease"]

    run(with_session(script, body))


# --- streams ----------------------------------------------------------------------------------------------------

def test_stream_updates_are_paced_to_the_ready_rate_and_overtaken_ones_coalesce():
    paced = {**READY, "limits": {**READY["limits"], "maxStreamUpdatesPerSecond": 5}}
    times = []

    async def script(peer):
        await peer.open_session(ready=paced)
        while (frame := await peer.receive(timeout=10.0)) is not None:
            times.append(asyncio.get_running_loop().time())
            if frame["type"] == "stream.start":
                await peer.ok(frame["ref"], suggestionIds=["s_1"], blockIds=["k_1"], leaseId="l_1")
            elif frame["type"] == "stream.update":
                await peer.ok(frame["ref"], **({"coalesced": True} if frame["content"][0]["n"] == 9 else {}))
            elif frame["type"] == "stream.end":
                await peer.ok(frame["ref"], removed=False)

    async def body(session, server):
        started = await session.stream_start("w1", session.view.read_set(["aaaaaaaaaaaa"]), "aaaaaaaaaaaa", "Table")
        assert (started.suggestion_id, started.block_id, started.lease_id) == ("s_1", "k_1", "l_1")
        results = await asyncio.gather(*(session.stream_update("w1", [{"n": n}]) for n in range(4)))
        assert [result.coalesced for result in results] == [False, True, True, False]
        assert (await session.stream_update("w1", [{"n": 9}])).coalesced
        assert await session.stream_end("w1", [{"n": 10}]) is False
        updates = [frame for frame in server.peers[0].received if frame["type"] == "stream.update"]
        assert [frame["content"] for frame in updates] == [[{"n": 0}], [{"n": 3}], [{"n": 9}]]
        sent = times[1:4]
        assert all(later - earlier >= 0.18 for earlier, later in zip(sent, sent[1:]))

    run(with_session(script, body))


def test_stream_cancel_frees_the_stream_slot():
    one = {**READY, "limits": {**READY["limits"], "maxOpenStreams": 1}}

    async def script(peer):
        await peer.open_session(ready=one)
        while (frame := await peer.receive(timeout=10.0)) is not None:
            if frame["type"] == "stream.start":
                await peer.ok(frame["ref"], suggestionIds=["s_" + frame["streamId"]], blockIds=["k"], leaseId="l")
            else:
                await peer.ok(frame["ref"])

    async def body(session, server):
        read = session.view.read_set(["aaaaaaaaaaaa"])
        await session.stream_start("w1", read, None)
        await session.stream_cancel("w1")
        assert (await session.stream_start("w2", read, None)).suggestion_id == "s_w2"
        assert server.peers[0].received[2] == {"type": "stream.cancel", "ref": server.peers[0].received[2]["ref"],
                                               "streamId": "w1"}

    run(with_session(script, body))


# --- events, stop and close -------------------------------------------------------------------------------------

def test_server_events_come_in_order_and_a_lease_end_frees_its_stream():
    one = {**READY, "limits": {**READY["limits"], "maxOpenStreams": 1}}

    async def script(peer):
        await peer.open_session(ready=one)
        frame = await peer.receive()
        await peer.ok(frame["ref"], suggestionIds=["s_1"], blockIds=["k_1"], leaseId="l_1")
        await peer.send({"type": "suggestion", "id": "s_0", "state": "accepted", "by": "user-7"})
        await peer.send({"type": "suggestion", "id": "s_0", "state": "rejected", "by": "user-7", "reason": "Too long"})
        await peer.send({"type": "lease.ended", "leaseId": "l_1", "reason": "edits"})
        frame = await peer.receive()
        await peer.ok(frame["ref"], suggestionIds=["s_2"], blockIds=["k_2"], leaseId="l_2")
        await peer.send({"type": "stopped", "reason": "access_lost"})
        await peer.close(4403, "access ended")

    async def body(session, server):
        read = session.view.read_set(["aaaaaaaaaaaa"])
        await session.stream_start("w1", read, None)
        assert await session.next_event(timeout=5) == SuggestionDecided("s_0", "accepted", "user-7")
        assert await session.next_event(timeout=5) == SuggestionDecided("s_0", "rejected", "user-7", "Too long")
        assert await session.next_event(timeout=5) == LeaseEnded("l_1", "edits", "w1")
        await session.stream_start("w2", read, None)
        assert await session.next_event(timeout=5) == Stopped("access_lost")
        closed = await session.next_event(timeout=5)
        assert isinstance(closed, Closed) and closed.close_code == 4403 and closed.cause is None
        assert await session.next_event(timeout=5) is closed
        with pytest.raises(errors.SessionClosed) as raised:
            await session.note(read, "aaaaaaaaaaaa", "late")
        assert raised.value.stopped_reason == "access_lost" and raised.value.close_code == 4403

    run(with_session(script, body))


def test_stop_waits_for_stopped_and_the_close():
    async def script(peer):
        await peer.open_session()
        frame = await peer.receive()
        await peer.ok(frame["ref"])
        await peer.send({"type": "stopped", "reason": "done"})
        await peer.close(1000, "stopped")

    async def body(session, server):
        await session.stop("done")
        assert session.closed
        assert server.peers[0].received[1]["type"] == "stop" and server.peers[0].received[1]["reason"] == "done"
        assert await session.next_event(timeout=1) == Stopped("done")
        closed = await session.next_event(timeout=1)
        assert closed.close_code == 1000 and closed.cause is None

    run(with_session(script, body))


def test_a_close_with_requests_pending_fails_them_with_its_cause():
    async def script(peer):
        await peer.open_session()
        await peer.receive()
        await peer.error("too_large")
        await peer.close(1009, "frame too large")

    async def body(session, server):
        with pytest.raises(errors.SessionClosed) as raised:
            await session.propose(session.view.read_set(["aaaaaaaaaaaa"]), [DeleteBlocks(["aaaaaaaaaaaa"])])
        assert raised.value.close_code == 1009 and isinstance(raised.value.cause, errors.TooLarge)
        closed = await session.next_event(timeout=1)
        assert isinstance(closed.cause, errors.TooLarge) and closed.cause.close_code == 1009

    run(with_session(script, body))


def test_a_rate_limit_close_after_ready_is_rate_limited():
    async def script(peer):
        await peer.open_session()
        await peer.close(4429, "rate limited")

    async def body(session, server):
        closed = await session.next_event(timeout=5)
        assert isinstance(closed.cause, errors.RateLimited) and closed.close_code == 4429

    run(with_session(script, body))


def test_logs_hold_no_token_frames_or_content(caplog):
    caplog.set_level(logging.DEBUG)

    async def script(peer):
        await peer.open_session()
        frame = await peer.receive()
        await peer.error("stale", frame["ref"], {"changed": ["aaaaaaaaaaaa"]})
        await peer.send({"type": "stopped", "reason": "failed"})
        await peer.close(1000, "stopped")

    async def body(session, server):
        with pytest.raises(errors.Stale):
            await session.propose(session.view.read_set(["aaaaaaaaaaaa"]), [InsertBlocks(None, PARAGRAPH)],
                                  reason="secret reason text")
        await session.next_event(timeout=5)

    run(with_session(script, body))
    logged = " ".join(record.getMessage() for record in caplog.records if record.name.startswith("app."))
    assert "collab: agent session sess-1" in logged
    for secret in (TOKEN, "private doc words", "secret reason text", "Contacts are", BLOCK_B["text"]):
        assert secret not in logged


# --- abandoned requests and malformed frames ----------------------------------------------------------------------

def test_a_stream_granted_after_its_caller_gave_up_is_cancelled():
    async def script(peer):
        await peer.open_session()
        start = await peer.receive()
        await asyncio.sleep(0.2)
        await peer.ok(start["ref"], suggestionIds=["s_1"], blockIds=["k_1"], leaseId="l_1")
        cancel = await peer.receive()
        await peer.ok(cancel["ref"])
        await peer.drain()

    async def body(session, server):
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(session.stream_start("w1", session.view.read_set(["aaaaaaaaaaaa"]), None), 0.05)
        for _ in range(100):
            if len(server.peers[0].received) == 3:
                break
            await asyncio.sleep(0.02)
        assert server.peers[0].received[2]["type"] == "stream.cancel"
        assert server.peers[0].received[2]["streamId"] == "w1"

    run(with_session(script, body))


def test_a_late_error_for_an_abandoned_request_is_not_the_cause_of_a_later_close():
    async def script(peer):
        await peer.open_session()
        note = await peer.receive()
        await asyncio.sleep(0.2)
        await peer.error("rate_limited", note["ref"], {"retryAfterMs": 10})
        await peer.send({"type": "stopped", "reason": "done"})
        await peer.close(1000, "stopped")

    async def body(session, server):
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(session.note(session.view.read_set(["aaaaaaaaaaaa"]), "aaaaaaaaaaaa", "x"), 0.05)
        assert await session.next_event(timeout=5) == Stopped("done")
        assert (await session.next_event(timeout=5)).cause is None

    run(with_session(script, body))


def test_an_ok_without_its_fields_is_an_internal_error():
    async def script(peer):
        await peer.open_session()
        frame = await peer.receive()
        await peer.ok(frame["ref"], suggestionIds=[])
        await peer.drain()

    async def body(session, server):
        with pytest.raises(errors.InternalError):
            await session.stream_start("w1", session.view.read_set(["aaaaaaaaaaaa"]), None)

    run(with_session(script, body))


def test_a_ready_without_a_session_id_fails_hello_at_once():
    async def script(peer):
        await peer.receive()
        await peer.send({"type": "ready"})
        await peer.drain()

    async def main():
        async with FakeCollabServer(script) as server:
            with pytest.raises(errors.InternalError):
                await asyncio.wait_for(open_session(server), 2)

    run(main())


def test_a_refused_stream_end_keeps_the_stream_open_and_counted():
    one = {**READY, "limits": {**READY["limits"], "maxOpenStreams": 1}}

    async def script(peer):
        await peer.open_session(ready=one)
        start = await peer.receive()
        await peer.ok(start["ref"], suggestionIds=["s_1"], blockIds=["k_1"], leaseId="l_1")
        end = await peer.receive()
        await peer.error("rate_limited", end["ref"], {"retryAfterMs": 10})
        end = await peer.receive()
        await peer.ok(end["ref"], removed=True)
        await peer.drain()

    async def body(session, server):
        read = session.view.read_set(["aaaaaaaaaaaa"])
        await session.stream_start("w1", read, None)
        with pytest.raises(errors.RateLimited):
            await session.stream_end("w1")
        with pytest.raises(errors.TooManyPending):
            await session.stream_start("w2", read, None)
        assert await session.stream_end("w1") is True

    run(with_session(script, body))
