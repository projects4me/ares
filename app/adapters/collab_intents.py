"""
Collab gateway: an agent session on the collab server's intent API (hermes
collab/docs/agent-intents-contract.md Part 1, as hermes collab/src/intents implements it; Clio D-003,
Hermes D-027). It implements services.collab_ports.

- CollabIntentsClient.open(doc_id, request_id, agent_id): WebSocket to COLLAB_URL + /intents (aiohttp, no
  Origin header), `hello` with the agent's delegated Gaia token, waits for `ready` and the first `snapshot`.
- CollabIntentsSession: one reader task keeps the DocView from `snapshot`/`changes`, answers each request
  by its ref (`ok` or the typed error of schemas.collab_errors) and queues the server's events.

Ready limits are checked before sending (frame size, changes per propose, open streams, leases held); the
server stays the judge of the rest. Never logged: the token, frames, doc content or prompts. Logs carry
message types, error codes, close codes and ids only.

Env: COLLAB_URL (e.g. ws://collab:1234), COLLAB_HELLO_TIMEOUT_SECONDS (default 30).
"""

import asyncio
import itertools
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

import aiohttp

from app.adapters.collab_stream_pacer import StreamPacer
from app.schemas import collab_errors as errors
from app.schemas.collab_doc_view import DocView
from app.schemas.collab_intents import (
    NOTE_SEVERITIES, PROTOCOL_VERSION, SCHEMA_VERSION, STOP_REASONS, Change, Closed, LeaseEnded, LeaseGranted,
    Limits, Proposed, Quote, ReadEntry, Ready, SessionEvent, Stopped, StreamStarted, StreamUpdated,
    SuggestionDecided,
)

logger = logging.getLogger(__name__)

INTENTS_PATH = "/intents"
DEFAULT_HELLO_TIMEOUT_SECONDS = 30.0
# Feed frames (a snapshot of a large doc) may be far larger than what an agent may send.
MAX_RECEIVE_BYTES = 32 * 1024 * 1024
STOP_CLOSE_TIMEOUT_SECONDS = 5.0
OBSERVE_HEARTBEAT_SECONDS = 30.0  # a half-open observe socket closes instead of waiting forever

TokenSource = Callable[[str], Awaitable[str]]
# Hears a feed frame (`snapshot` or `changes`) and the view it was applied to.
FeedListener = Callable[[dict, DocView], None]


@dataclass
class _Pending:
    """A request waiting for its `ok` or `error`."""

    answer: asyncio.Future
    read: Optional[Callable[[dict], Any]]
    abandon: Optional[Callable[[Any], None]]


class CollabIntentsClient:
    """Opens agent sessions; owns the aiohttp client session they run on."""

    def __init__(self, base_url: str, token_source: TokenSource, http: Optional[aiohttp.ClientSession] = None,
                 hello_timeout: float = DEFAULT_HELLO_TIMEOUT_SECONDS):
        self._url = (base_url or "").rstrip("/") + INTENTS_PATH
        self._token_source = token_source
        self._http = http
        self._owns_http = http is None
        self._hello_timeout = hello_timeout

    @classmethod
    def from_env(cls, token_source: TokenSource) -> "CollabIntentsClient":
        """token_source(agent_id) gives the agent's delegated Gaia token (GaiaDocassistClient.agent_token)."""
        return cls(os.getenv("COLLAB_URL", ""), token_source,
                   hello_timeout=_positive_float_env("COLLAB_HELLO_TIMEOUT_SECONDS", DEFAULT_HELLO_TIMEOUT_SECONDS))

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.close()
            self._http = None

    async def open(self, doc_id: str, request_id: str, agent_id: str) -> "CollabIntentsSession":
        if not doc_id or not request_id or not agent_id:
            raise ValueError("doc_id, request_id and agent_id are required")
        session = await self._hello(agent_id, {"docId": doc_id, "requestId": request_id})
        logger.info("collab: agent session %s ready on doc %s (request %s)", session.ready.session_id, doc_id,
                    request_id)
        return session

    async def observe(self, doc_id: str, agent_id: str,
                      on_feed: Optional["FeedListener"] = None) -> "CollabIntentsSession":
        """A read-only observe session (§1.12, Hermes D-036): `hello` with observe and no requestId. on_feed hears
        every `snapshot` and `changes` frame once the view applied it, from the first snapshot on."""
        if not doc_id or not agent_id:
            raise ValueError("doc_id and agent_id are required")
        session = await self._hello(agent_id, {"observe": True, "docId": doc_id}, on_feed,
                                    heartbeat=OBSERVE_HEARTBEAT_SECONDS)
        logger.info("collab: observe session %s ready on doc %s", session.ready.session_id, doc_id)
        return session

    async def _hello(self, agent_id: str, fields: dict,
                     on_feed: Optional["FeedListener"] = None,
                     heartbeat: Optional[float] = None) -> "CollabIntentsSession":
        token = await self._token_source(agent_id)
        if self._http is None:
            self._http = aiohttp.ClientSession()
        try:
            ws = await self._http.ws_connect(self._url, max_msg_size=MAX_RECEIVE_BYTES, autoping=True,
                                                heartbeat=heartbeat)
        except (aiohttp.ClientError, OSError) as error:
            logger.warning("collab: intents connection failed (%s)", type(error).__name__)
            raise errors.SessionClosed(None, "The collab server could not be reached") from error
        session = CollabIntentsSession(ws, on_feed)
        await session.hello({"type": "hello", "protocolVersion": PROTOCOL_VERSION, "schemaVersion": SCHEMA_VERSION,
                             **fields, "token": token}, self._hello_timeout)
        return session


class CollabIntentsSession:
    """One agent session: the socket, its reader, the requests waiting for an answer and the event queue."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse, on_feed: Optional[FeedListener] = None):
        self._ws = ws
        self._on_feed = on_feed
        self._view = DocView()
        self._ready: Optional[Ready] = None
        self._opened: Optional[asyncio.Future] = None
        self._pending: Dict[str, _Pending] = {}
        self._cleanups: set = set()
        self._refs = (f"r{number}" for number in itertools.count(1))
        self._events: "asyncio.Queue[SessionEvent]" = asyncio.Queue()
        self._update_waiters: List[asyncio.Future] = []
        self._streams: Dict[str, str] = {}  # streamId -> leaseId
        self._leases: set = set()  # leases held outside streams
        self._pacer: Optional[StreamPacer] = None
        self._last_error: Optional[errors.CollabError] = None
        self._stopped_reason: Optional[str] = None
        self._closed_event: Optional[Closed] = None
        self._reader: Optional[asyncio.Task] = None
        self._close_reason = ""

    # --- the port -------------------------------------------------------------------------------------------

    @property
    def ready(self) -> Ready:
        return self._ready

    @property
    def view(self) -> DocView:
        return self._view

    @property
    def closed(self) -> bool:
        return self._closed_event is not None

    async def wait_for_update(self, after_seq: Optional[int] = None, timeout: Optional[float] = None) -> int:
        target = self._view.seq if after_seq is None else after_seq
        while True:
            if self._view.in_sync and self._view.seq is not None and (target is None or self._view.seq > target):
                return self._view.seq
            self._raise_if_closed()
            waiter = asyncio.get_running_loop().create_future()
            self._update_waiters.append(waiter)
            try:
                await asyncio.wait_for(waiter, timeout)
            finally:
                if waiter in self._update_waiters:
                    self._update_waiters.remove(waiter)

    async def next_event(self, timeout: Optional[float] = None) -> SessionEvent:
        if self._events.empty() and self._closed_event is not None:
            return self._closed_event
        return await asyncio.wait_for(self._events.get(), timeout)

    async def propose(self, read_set: Sequence[ReadEntry], changes: Sequence[Change],
                      reason: Optional[str] = None) -> Proposed:
        if not changes:
            raise ValueError("A propose needs at least one change")
        if len(changes) > self._ready.limits.max_changes_per_propose:
            raise errors.TooLarge("More changes than maxChangesPerPropose")
        frame = {"type": "propose", "readSet": _read_set(read_set), "changes": [c.to_frame() for c in changes]}
        if reason is not None:
            frame["reason"] = reason
        ok = await self._request(frame)
        return Proposed(list(ok.get("suggestionIds") or []), list(ok.get("blockIds") or []))

    async def stream_start(self, stream_id: str, read_set: Sequence[ReadEntry], after: Optional[str],
                           reason: Optional[str] = None) -> StreamStarted:
        if len(self._streams) >= self._ready.limits.max_open_streams:
            raise errors.TooManyPending("Open streams at maxOpenStreams")
        self._check_lease_room()
        frame = {"type": "stream.start", "streamId": stream_id, "readSet": _read_set(read_set), "after": after}
        if reason is not None:
            frame["reason"] = reason
        def read(ok: dict) -> StreamStarted:
            started = StreamStarted(ok["suggestionIds"][0], ok["blockIds"][0], ok["leaseId"])
            self._streams[stream_id] = started.lease_id
            return started

        return await self._request(frame, read, abandon=lambda _started: self._clean_up(
            "stream.cancel", self.stream_cancel(stream_id)))

    async def stream_update(self, stream_id: str, content: List[dict]) -> StreamUpdated:
        sent, ok = await self._pacer.run(stream_id, lambda: self._request(
            {"type": "stream.update", "streamId": stream_id, "content": content}))
        if not sent:
            return StreamUpdated(coalesced=True)
        return StreamUpdated(coalesced=bool(ok.get("coalesced")))

    async def stream_end(self, stream_id: str, content: Optional[List[dict]] = None) -> bool:
        frame = {"type": "stream.end", "streamId": stream_id}
        if content is not None:
            frame["content"] = content
        ok = await self._ending_stream(stream_id, self._request(frame))
        return bool(ok.get("removed"))

    async def stream_cancel(self, stream_id: str) -> None:
        await self._ending_stream(stream_id, self._request({"type": "stream.cancel", "streamId": stream_id}))

    async def note(self, read_set: Sequence[ReadEntry], block_id: str, text: str, quote: Optional[Quote] = None,
                   severity: str = "info") -> str:
        if severity not in NOTE_SEVERITIES:
            raise ValueError(f"severity must be one of {', '.join(NOTE_SEVERITIES)}")
        frame = {"type": "note", "readSet": _read_set(read_set), "blockId": block_id, "text": text,
                 "severity": severity}
        if quote is not None:
            frame["quote"] = quote.to_frame()
        return await self._request(frame, lambda ok: str(ok["noteId"]))

    async def lease(self, read_set: Sequence[ReadEntry], block_ids: Sequence[str]) -> LeaseGranted:
        self._check_lease_room()
        def read(ok: dict) -> LeaseGranted:
            granted = LeaseGranted(ok["leaseId"], ok.get("editsLeft", self._ready.limits.lease_edits))
            self._leases.add(granted.lease_id)
            return granted

        return await self._request({"type": "lease", "readSet": _read_set(read_set), "blockIds": list(block_ids)},
                                   read, abandon=lambda granted: self._clean_up(
                                       "lease.release", self.lease_release(granted.lease_id)))

    async def lease_release(self, lease_id: str) -> None:
        try:
            await self._request({"type": "lease.release", "leaseId": lease_id})
        except (errors.NotFound, errors.SessionClosed):
            self._leases.discard(lease_id)
            raise
        self._leases.discard(lease_id)

    async def stop(self, reason: str) -> None:
        if reason not in STOP_REASONS:
            raise ValueError(f"reason must be one of {', '.join(STOP_REASONS)}")
        await self._request({"type": "stop", "reason": reason})
        try:
            await asyncio.wait_for(asyncio.shield(self._reader), STOP_CLOSE_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.warning("collab: agent session %s not closed after stop", self._session_id())
            await self.aclose()

    async def aclose(self) -> None:
        if not self._ws.closed:
            await self._ws.close()
        if self._reader is not None:
            await asyncio.shield(self._reader)
        # The socket is closed, so the undo requests of abandoned grants fail fast; none outlives the session.
        if self._cleanups:
            await asyncio.gather(*list(self._cleanups), return_exceptions=True)

    # --- hello ----------------------------------------------------------------------------------------------

    async def hello(self, frame: dict, timeout: float) -> None:
        """Sends `hello` and waits for `ready` and the first `snapshot`; raises the refusal."""
        loop = asyncio.get_running_loop()
        self._opened = loop.create_future()
        self._reader = asyncio.create_task(self._read())
        try:
            await self._send(json.dumps(frame))
            await asyncio.wait_for(asyncio.shield(self._opened), timeout)
        except asyncio.TimeoutError:
            logger.warning("collab: no ready within %ss", timeout)
            await self.aclose()
            raise errors.SessionClosed(self._closed_code(), "No ready from the collab server in time")
        except BaseException:
            await self.aclose()
            raise

    # --- requests -------------------------------------------------------------------------------------------

    async def _request(self, frame: dict, read: Optional[Callable[[dict], Any]] = None,
                       abandon: Optional[Callable[[Any], None]] = None) -> Any:
        """Sends frame with a new ref and returns read(ok) (the `ok` itself without read).

        read runs as the reader reads the `ok`, before any later frame, so what it records (a stream's lease) is in
        place for a `lease.ended` right behind it. It runs even when the caller stopped waiting (cancelled, timed
        out); abandon(result) then undoes what the server granted. An `ok` read cannot parse is InternalError."""
        self._raise_if_closed()
        ref = next(self._refs)
        data = json.dumps({**frame, "ref": ref}, separators=(",", ":"))
        if len(data.encode("utf-8")) > self._ready.limits.max_frame_bytes:
            raise errors.TooLarge("Frame over maxFrameBytes")
        request = _Pending(asyncio.get_running_loop().create_future(), read, abandon)
        self._pending[ref] = request
        try:
            await self._send(data)
        except errors.SessionClosed:
            self._pending.pop(ref, None)
            raise
        # Left pending when the caller stops waiting: the reader still reads its answer (and abandons it).
        return await request.answer

    async def _send(self, data: str) -> None:
        try:
            await self._ws.send_str(data)
        except (ConnectionError, RuntimeError, aiohttp.ClientError) as error:
            raise self._session_closed() from error

    async def _ending_stream(self, stream_id: str, request: Awaitable[dict]) -> dict:
        """Awaits a request that ends a stream and forgets the stream once the server has (ok, not_found, closed);
        any other failure leaves it open there, so it stays counted here."""
        try:
            ok = await request
        except (errors.NotFound, errors.SessionClosed):
            self._end_stream(stream_id)
            raise
        self._end_stream(stream_id)
        return ok

    def _clean_up(self, what: str, request: Awaitable[None]) -> None:
        """Runs the request that undoes a grant nobody waited for; a failure is logged by its code only."""
        async def run() -> None:
            try:
                await request
            except errors.CollabError as error:
                logger.info("collab: agent session %s %s of an abandoned grant failed (%s)", self._session_id(),
                            what, error.code)

        task = asyncio.ensure_future(run())
        self._cleanups.add(task)
        task.add_done_callback(self._cleanups.discard)

    def _check_lease_room(self) -> None:
        if len(self._leases) + len(self._streams) >= self._ready.limits.max_leases:
            raise errors.TooManyPending("Leases held at maxLeases")

    def _end_stream(self, stream_id: str) -> None:
        self._streams.pop(stream_id, None)
        if self._pacer is not None:
            self._pacer.forget(stream_id)

    # --- the reader -----------------------------------------------------------------------------------------

    async def _read(self) -> None:
        try:
            while True:
                message = await self._ws.receive()
                if message.type == aiohttp.WSMsgType.TEXT:
                    self._receive(message.data)
                elif message.type == aiohttp.WSMsgType.CLOSE:
                    self._close_reason = message.extra if isinstance(message.extra, str) else ""
                    break
                elif message.type in (aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        except Exception as error:  # noqa: BLE001 - any reader failure ends the session the same way
            logger.warning("collab: agent session %s reader failed (%s)", self._session_id(), type(error).__name__)
        finally:
            self._finish()

    def _receive(self, data: str) -> None:
        try:
            frame = json.loads(data)
        except ValueError:
            logger.warning("collab: agent session %s got a frame that is not JSON", self._session_id())
            return
        if not isinstance(frame, dict):
            return
        handler = _HANDLERS.get(frame.get("type"))
        if handler is None:
            logger.warning("collab: agent session %s got an unknown frame type", self._session_id())
            return
        try:
            handler(self, frame)
        except (KeyError, TypeError, ValueError, IndexError) as error:
            logger.warning("collab: agent session %s could not read a %s frame (%s)", self._session_id(),
                           frame.get("type"), type(error).__name__)

    def _on_ready(self, frame: dict) -> None:
        if not isinstance(frame.get("sessionId"), str):
            if self._opened is not None and not self._opened.done():
                self._opened.set_exception(errors.InternalError("ready lacks its sessionId"))
            return
        limits = Limits.from_frame(frame.get("limits"))
        self._ready = Ready(frame["sessionId"], frame.get("actedFor"), frame.get("checkpointVersionId"), limits)
        self._pacer = StreamPacer(limits.max_stream_updates_per_second)

    def _on_snapshot(self, frame: dict) -> None:
        self._view.apply_snapshot(frame)
        if self._opened is not None and not self._opened.done() and self._ready is not None:
            self._opened.set_result(None)
        self._wake_update_waiters()
        self._hand_on_feed(frame)

    def _on_changes(self, frame: dict) -> None:
        if self._view.apply_changes(frame):
            self._wake_update_waiters()
            self._hand_on_feed(frame)
        else:
            logger.warning("collab: agent session %s feed seq gap at %s; waiting for a snapshot",
                           self._session_id(), frame.get("seq"))

    def _on_ok(self, frame: dict) -> None:
        request = self._pending.pop(frame.get("ref"), None)
        if request is None:
            return
        try:
            result = request.read(frame) if request.read is not None else frame
        except (KeyError, TypeError, IndexError, ValueError):
            if not request.answer.done():
                request.answer.set_exception(errors.InternalError("The ok lacks the fields its request answers"))
            return
        if not request.answer.done():
            request.answer.set_result(result)
        elif request.abandon is not None:
            request.abandon(result)

    def _on_error(self, frame: dict) -> None:
        error = errors.error_from_frame(frame)
        ref = frame.get("ref")
        logger.info("collab: agent session %s error %s", self._session_id(), error.code)
        if ref is not None:
            # The answer to a request; when nobody waits for it any more (cancelled) it is dropped.
            request = self._pending.pop(ref, None)
            if request is not None and not request.answer.done():
                request.answer.set_exception(error)
            return
        # Without a ref it ends the connection: the hello refusal, or a fatal frame after ready. The close that
        # follows reports it, with its close code.
        self._last_error = error

    def _on_suggestion(self, frame: dict) -> None:
        self._events.put_nowait(SuggestionDecided(frame["id"], frame["state"], frame.get("by"), frame.get("reason")))

    def _on_lease_ended(self, frame: dict) -> None:
        lease_id = frame["leaseId"]
        stream_id = next((sid for sid, lid in self._streams.items() if lid == lease_id), None)
        if stream_id is not None:
            self._end_stream(stream_id)
        self._leases.discard(lease_id)
        self._events.put_nowait(LeaseEnded(lease_id, frame.get("reason") or "", stream_id))

    def _on_stopped(self, frame: dict) -> None:
        self._stopped_reason = frame.get("reason")
        self._events.put_nowait(Stopped(self._stopped_reason or ""))

    def _finish(self) -> None:
        if self._closed_event is not None:
            return
        code = self._closed_code()
        reason = self._close_reason
        cause = self._closing_error(code, reason)
        self._closed_event = Closed(code, reason or "", cause)
        logger.info("collab: agent session %s closed (%s%s)", self._session_id(), code,
                    f", {cause.code}" if cause else "")
        closed = self._session_closed()
        if self._opened is not None and not self._opened.done():
            self._opened.set_exception(cause if cause is not None and self._ready is None else closed)
        for request in self._pending.values():
            if not request.answer.done():
                request.answer.set_exception(closed)
        self._pending.clear()
        self._wake_update_waiters()
        self._events.put_nowait(self._closed_event)

    # --- helpers --------------------------------------------------------------------------------------------

    def _hand_on_feed(self, frame: dict) -> None:
        if self._on_feed is None:
            return
        try:
            self._on_feed(frame, self._view)
        except Exception as error:  # noqa: BLE001 - a listener's failure must not end the reader
            logger.warning("collab: session %s feed listener failed (%s)", self._session_id(), type(error).__name__)

    def _closing_error(self, code: Optional[int], reason: str) -> Optional[errors.CollabError]:
        """What the session closed with: nothing after `stopped` (its reason says why), else the last error frame
        without a ref, else what the close code stands for (4429 after ready is the message rate, §1.9)."""
        if self._stopped_reason is not None:
            return None
        if self._last_error is not None:
            self._last_error.close_code = code
            return self._last_error
        if code == 4429 and self._ready is not None:
            return errors.RateLimited(reason, close_code=code)
        return errors.error_from_close(code, reason)

    def _session_closed(self) -> errors.SessionClosed:
        event = self._closed_event
        if event is None:
            return errors.SessionClosed(self._closed_code(), "The collab session is closing", self._last_error,
                                        self._stopped_reason)
        return errors.SessionClosed(event.close_code, event.reason, event.cause, self._stopped_reason)

    def _raise_if_closed(self) -> None:
        if self._closed_event is not None or self._ws.closed:
            raise self._session_closed()

    def _wake_update_waiters(self) -> None:
        for waiter in self._update_waiters:
            if not waiter.done():
                waiter.set_result(None)
        self._update_waiters.clear()

    def _closed_code(self) -> Optional[int]:
        return self._ws.close_code

    def _session_id(self) -> str:
        return self._ready.session_id if self._ready is not None else "-"


_HANDLERS: Dict[str, Callable[[CollabIntentsSession, dict], None]] = {
    "ready": CollabIntentsSession._on_ready,
    "snapshot": CollabIntentsSession._on_snapshot,
    "changes": CollabIntentsSession._on_changes,
    "ok": CollabIntentsSession._on_ok,
    "error": CollabIntentsSession._on_error,
    "suggestion": CollabIntentsSession._on_suggestion,
    "lease.ended": CollabIntentsSession._on_lease_ended,
    "stopped": CollabIntentsSession._on_stopped,
}


def _read_set(read_set: Sequence[ReadEntry]) -> List[dict]:
    return [entry.to_frame() for entry in read_set]


def _positive_float_env(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name) or default)
    except ValueError:
        logger.warning("%s is not a number; using %s", name, default)
        return default
    return value if value > 0 else default
