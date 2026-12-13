"""
ASGI middleware that answers an exception no handler caught with a plain 500 and logs it. It runs
inside TraceContextMiddleware, so the log line keeps the request's correlation_id and the 500
keeps its X-Correlation-Id; Starlette's own ServerErrorMiddleware sits outside the trace.
"""

import logging

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)


class UnhandledErrorMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        response_started = False

        async def send_tracking_start(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, send_tracking_start)
        except Exception:
            logger.exception("Unhandled error in %s %s", scope.get("method"), scope.get("path"))
            if response_started:
                raise
            await PlainTextResponse("Internal Server Error", status_code=500)(scope, receive, send)
