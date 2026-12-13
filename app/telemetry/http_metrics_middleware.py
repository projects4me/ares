"""
ASGI middleware that records every HTTP request in HttpServerMetrics: by route template (not
the raw path, so ids do not multiply the series), method and response status. A request no
route matches is recorded under the route "unmatched"; one that raised, with status 500; a
non-standard method, as "_OTHER".
"""

import time

from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.telemetry.metrics import HttpServerMetrics

UNMATCHED = "unmatched"
OTHER_METHOD = "_OTHER"
# Any other method token is recorded as _OTHER, so clients cannot multiply the series.
KNOWN_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"})


class HttpMetricsMiddleware:
    def __init__(self, app: ASGIApp, metrics: HttpServerMetrics):
        self.app = app
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = {"code": 500}

        async def send_recording_status(message: Message) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_recording_status)
        finally:
            self._metrics.record(route_template(scope), method_label(scope), status["code"],
                                 time.perf_counter() - started)


def route_template(scope: Scope) -> str:
    """The path template of the route that serves the request, e.g. /docs/{id}, or "unmatched"."""
    route = scope.get("route")
    if route is not None and getattr(route, "path", None):
        return route.path
    app = scope.get("app")
    for candidate in getattr(app, "routes", ()):
        match, _ = candidate.matches(scope)
        if match == Match.FULL and getattr(candidate, "path", None):
            return candidate.path
    return UNMATCHED


def method_label(scope: Scope) -> str:
    method = scope.get("method", "")
    return method if method in KNOWN_METHODS else OTHER_METHOD
