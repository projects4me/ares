"""
ASGI middleware that runs each HTTP request inside its trace: it continues the caller's
traceparent (or starts a new trace), makes it the current trace for the request, and returns
the correlation id as X-Correlation-Id, as Gaia does.
"""

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.telemetry import trace_context

CORRELATION_HEADER = "X-Correlation-Id"


class TraceContextMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        context = trace_context.TraceContext.from_traceparent(Headers(scope=scope).get(trace_context.HEADER))

        async def send_with_correlation(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                MutableHeaders(scope=message)[CORRELATION_HEADER] = context.correlation_id
            await send(message)

        token = trace_context.activate(context)
        try:
            await self.app(scope, receive, send_with_correlation)
        finally:
            trace_context.deactivate(token)
