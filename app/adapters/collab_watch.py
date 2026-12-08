"""
Collab gateway: the watch connection of Clio's proactive mode (hermes collab/docs/agent-intents-contract.md §1.11,
Hermes D-035; Clio D-008). It implements services.collab_watch_ports.ActivitySource.

The first frame on COLLAB_URL + /intents is `watch` with the ares service token; after `watching` the server sends
`activity` pings for loaded docs in a proactive AI mode, which pings() yields as schemas.clio_observe.ActivityPing.
Every connect takes a fresh token from the source (gaia_auth.GaiaAuth): one refused as unauthenticated is
invalidated, so the next connect signs in again. The server ends a watch only when it stops, so the watch
reconnects after any close or failure, with exponential backoff and jitter like adapters.hermes_listener; only a
watch that stayed up STABLE_WATCH_SECONDS resets the backoff.

Never logged: the token or frames. Logs carry the watch id, error codes, close codes and doc ids only.

Env: COLLAB_URL (e.g. ws://collab:1234).
"""

import asyncio
import json
import logging
import os
import random
import time
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Optional, Protocol

import aiohttp

from app.adapters.collab_intents import INTENTS_PATH
from app.schemas.clio_observe import ActivityPing
from app.schemas.collab_intents import PROTOCOL_VERSION

logger = logging.getLogger(__name__)

WATCHING_TIMEOUT_SECONDS = 10.0
BACKOFF_MIN_SECONDS = 1.0
BACKOFF_MAX_SECONDS = 60.0
STABLE_WATCH_SECONDS = 30.0
PROACTIVE_MODES = ("mine", "everywhere")
UNAUTHENTICATED_CLOSE = 4401
HEARTBEAT_SECONDS = 30.0  # a half-open socket (pod killed, NAT dropped) closes and the loop reconnects


class TokenSource(Protocol):
    """The ares service token (adapters.gaia_auth.GaiaAuth)."""

    async def token(self) -> str: ...

    async def invalidate(self, token: str) -> None: ...


@dataclass
class _Attempt:
    watching: bool = False


class CollabWatch:
    """Owns the watch socket: connect, `watch`, read pings, reconnect."""

    def __init__(self, base_url: str, tokens: TokenSource, http: Optional[aiohttp.ClientSession] = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 backoff_min: float = BACKOFF_MIN_SECONDS, backoff_max: float = BACKOFF_MAX_SECONDS,
                 watching_timeout: float = WATCHING_TIMEOUT_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._url = (base_url or "").rstrip("/") + INTENTS_PATH
        self._tokens = tokens
        self._http = http
        self._owns_http = http is None
        self._sleep = sleep
        self._backoff_min = backoff_min
        self._backoff_max = backoff_max
        self._watching_timeout = watching_timeout
        self._clock = clock

    @classmethod
    def from_env(cls, tokens: TokenSource) -> "CollabWatch":
        return cls(os.getenv("COLLAB_URL", ""), tokens)

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.close()
            self._http = None

    async def pings(self) -> AsyncIterator[ActivityPing]:
        failures = 0
        while True:
            started = self._clock()
            attempt = _Attempt()
            async for ping in self._connection(attempt):
                yield ping
            stable = attempt.watching and self._clock() - started >= STABLE_WATCH_SECONDS
            failures = 0 if stable else failures + 1
            await self._sleep(self._delay(failures))

    def _delay(self, failures: int) -> float:
        return min(self._backoff_min * 2 ** min(failures, 16), self._backoff_max) * random.uniform(0.5, 1.0)

    async def _connection(self, attempt: _Attempt) -> AsyncIterator[ActivityPing]:
        """One watch: connect and say `watch`, then yield its pings until it closes. Failures end it quietly."""
        try:
            token = await self._tokens.token()
        except Exception as error:  # noqa: BLE001 - any sign-in failure means try again later
            logger.warning("collab: watch has no service token (%s)", type(error).__name__)
            return
        if self._http is None:
            self._http = aiohttp.ClientSession()
        try:
            ws = await self._http.ws_connect(self._url, autoping=True, heartbeat=HEARTBEAT_SECONDS)
        except (aiohttp.ClientError, OSError) as error:
            logger.warning("collab: watch connection failed (%s)", type(error).__name__)
            return
        try:
            await ws.send_str(json.dumps({"type": "watch", "protocolVersion": PROTOCOL_VERSION, "token": token}))
            first = await self._frame(ws, self._watching_timeout)
            if first is None or first.get("type") != "watching":
                await self._refused(ws, first, token)
                return
            attempt.watching = True
            logger.info("collab: watch %s open", first.get("watchId"))
            while True:
                frame = await self._frame(ws)
                if frame is None:
                    break
                ping = _ping(frame)
                if ping is not None:
                    yield ping
                elif frame.get("type") == "error" and frame.get("ref") is None:
                    logger.info("collab: watch error %s", frame.get("code"))
                elif frame.get("type") == "stopped":
                    logger.info("collab: watch stopped (%s)", frame.get("reason"))
            if ws.close_code == UNAUTHENTICATED_CLOSE:
                await self._tokens.invalidate(token)
            logger.info("collab: watch closed (%s)", ws.close_code)
        except (asyncio.TimeoutError, aiohttp.ClientError, ConnectionError, RuntimeError) as error:
            logger.warning("collab: watch failed (%s)", type(error).__name__)
        finally:
            await ws.close()

    async def _refused(self, ws: aiohttp.ClientWebSocketResponse, frame: Optional[dict], token: str) -> None:
        """The server refused the watch (or closed): log why; drop a token it refused."""
        code = frame.get("code") if isinstance(frame, dict) and frame.get("type") == "error" else None
        if code is not None:
            await self._frame(ws, self._watching_timeout)  # the close that follows the refusal
        if code == "unauthenticated" or ws.close_code == UNAUTHENTICATED_CLOSE:
            await self._tokens.invalidate(token)
        logger.warning("collab: watch refused (%s, close %s)", code, ws.close_code)

    @staticmethod
    async def _frame(ws: aiohttp.ClientWebSocketResponse, timeout: Optional[float] = None) -> Optional[dict]:
        """The next JSON object frame; None once the socket closes. Frames that are not objects are skipped."""
        while True:
            message = await ws.receive(timeout)
            if message.type != aiohttp.WSMsgType.TEXT:
                if message.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED,
                                    aiohttp.WSMsgType.ERROR):
                    return None
                continue
            try:
                frame = json.loads(message.data)
            except ValueError:
                logger.warning("collab: watch got a frame that is not JSON")
                continue
            if isinstance(frame, dict):
                return frame


def _ping(frame: dict) -> Optional[ActivityPing]:
    """An `activity` frame as a ping; None for any other frame or one without its doc, project or proactive mode."""
    if frame.get("type") != "activity":
        return None
    doc_id, project_id, ai_mode = frame.get("docId"), frame.get("projectId"), frame.get("aiMode")
    if not (isinstance(doc_id, str) and doc_id and isinstance(project_id, str) and ai_mode in PROACTIVE_MODES):
        logger.warning("collab: watch got an activity without its doc, project or proactive mode")
        return None
    by = frame.get("by") if isinstance(frame.get("by"), list) else []
    people = tuple(dict.fromkeys(person for person in by if isinstance(person, str) and person))
    at = frame.get("at") if isinstance(frame.get("at"), str) else ""
    return ActivityPing(doc_id, project_id, ai_mode, people, at)
