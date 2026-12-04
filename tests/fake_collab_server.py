"""
An in-test fake of the collab server's `/intents` WebSocket (hermes collab/docs/agent-intents-contract.md
Part 1) on loopback, port 0. Each connection runs a script: async def script(peer), which reads the
client's frames and answers as the test needs. No live collab server is ever called.
"""

import asyncio
import contextlib
import json
from typing import Awaitable, Callable, List, Optional

from aiohttp import WSMsgType, web

READY = {"type": "ready", "sessionId": "sess-1", "actedFor": "user-7", "checkpointVersionId": "ver-3",
         "limits": {"maxFrameBytes": 262144, "maxChangesPerPropose": 50, "maxStreamUpdatesPerSecond": 10,
                    "leaseEdits": 5, "maxOpenSuggestions": 20, "maxOpenNotes": 100, "maxOpenStreams": 2,
                    "maxLeases": 5}}

BLOCK_A = {"blockId": "aaaaaaaaaaaa", "hash": "h-a1", "type": "paragraph", "text": "Contacts are",
           "node": {"type": "paragraph", "content": [{"type": "text", "text": "Contacts are"}]}, "parentId": None}
BLOCK_B = {"blockId": "bbbbbbbbbbbb", "hash": "h-b1", "type": "heading", "text": "Fields",
           "node": {"type": "heading", "attrs": {"level": 2}}, "parentId": None}
SNAPSHOT = {"type": "snapshot", "seq": 0, "schemaVersion": 1, "blocks": [BLOCK_A, BLOCK_B],
            "suggestions": [], "notes": []}


class Peer:
    """The server side of one agent connection."""

    def __init__(self, request: web.Request, ws: web.WebSocketResponse):
        self.request = request
        self.ws = ws
        self.received: List[dict] = []

    @property
    def headers(self):
        return self.request.headers

    async def receive(self, timeout: float = 5.0) -> Optional[dict]:
        """The next frame from the client, None once it closed."""
        message = await self.ws.receive(timeout)
        if message.type != WSMsgType.TEXT:
            return None
        frame = json.loads(message.data)
        self.received.append(frame)
        return frame

    async def send(self, frame: dict) -> None:
        await self.ws.send_str(json.dumps(frame))

    async def ok(self, ref: str, **fields) -> None:
        await self.send({**fields, "type": "ok", "ref": ref})

    async def error(self, code: str, ref: Optional[str] = None, details: Optional[dict] = None) -> None:
        frame = {"type": "error", "code": code, "message": f"refused: {code}"}
        if ref is not None:
            frame["ref"] = ref
        if details is not None:
            frame["details"] = details
        await self.send(frame)

    async def open_session(self, ready: Optional[dict] = None, snapshot: Optional[dict] = None) -> dict:
        """Reads the hello and answers ready and snapshot; returns the hello."""
        hello = await self.receive()
        await self.send(ready or READY)
        await self.send(snapshot or SNAPSHOT)
        return hello

    async def close(self, code: int = 1000, reason: str = "") -> None:
        await self.ws.close(code=code, message=reason.encode())

    async def drain(self) -> None:
        """Reads until the client closes."""
        while await self.receive(timeout=10.0) is not None:
            pass


class FakeCollabServer:
    def __init__(self, script: Callable[[Peer], Awaitable[None]]):
        self.script = script
        self.peers: List[Peer] = []
        self.paths: List[str] = []
        self.url = ""
        self._runner: Optional[web.AppRunner] = None
        self.done = asyncio.Event()

    async def _handle(self, request: web.Request) -> web.WebSocketResponse:
        self.paths.append(request.path)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        peer = Peer(request, ws)
        self.peers.append(peer)
        try:
            await self.script(peer)
        finally:
            self.done.set()
        if not ws.closed:
            await ws.close()
        return ws

    async def __aenter__(self) -> "FakeCollabServer":
        app = web.Application()
        app.router.add_get("/intents", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc) -> None:
        with contextlib.suppress(Exception):
            await self._runner.cleanup()
