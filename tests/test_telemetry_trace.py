"""Trace context: parsing a traceparent, the middleware (traceparent in, X-Correlation-Id out, the trace
current during the request) and the child traceparent on Ares' calls to Gaia and Mnemosyne."""

import asyncio
import logging
import re

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.adapters.gaia_auth import GaiaAuth
from app.adapters.gaia_client import GaiaClient
from app.adapters.mnemosyne_client import MnemosyneClient
from app.telemetry import trace_context
from app.telemetry.trace_context import TraceContext
from app.telemetry.trace_middleware import CORRELATION_HEADER, TraceContextMiddleware
from app.telemetry.unhandled_error_middleware import UnhandledErrorMiddleware

TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
PARENT_SPAN = "00f067aa0ba902b7"
TRACEPARENT = f"00-{TRACE_ID}-{PARENT_SPAN}-01"
CHILD = re.compile(rf"^00-{TRACE_ID}-([0-9a-f]{{16}})-01$")


def test_a_valid_traceparent_is_continued_with_a_new_span():
    context = TraceContext.from_traceparent(TRACEPARENT)
    assert context.trace_id == TRACE_ID and context.correlation_id == TRACE_ID
    assert context.parent_span_id == PARENT_SPAN
    assert context.span_id != PARENT_SPAN and len(context.span_id) == 16
    assert context.traceparent() == f"00-{TRACE_ID}-{context.span_id}-01"


@pytest.mark.parametrize("header", [
    None, "", "garbage", f"00-{TRACE_ID}-{PARENT_SPAN}", f"ff-{TRACE_ID}-{PARENT_SPAN}-01",
    f"00-{'0' * 32}-{PARENT_SPAN}-01", f"00-{TRACE_ID}-{'0' * 16}-01", f"00-{TRACE_ID.upper()}-{PARENT_SPAN}-01",
    f"00-{TRACE_ID}-{PARENT_SPAN}-01-extra",
])
def test_a_missing_or_invalid_traceparent_starts_a_new_trace(header):
    context = TraceContext.from_traceparent(header)
    assert context.trace_id != TRACE_ID and re.fullmatch(r"[0-9a-f]{32}", context.trace_id)
    assert context.parent_span_id is None and context.flags == "01"


def test_a_higher_version_is_read_as_version_00():
    context = TraceContext.from_traceparent(f"01-{TRACE_ID}-{PARENT_SPAN}-00-more")
    assert (context.trace_id, context.parent_span_id, context.flags) == (TRACE_ID, PARENT_SPAN, "00")


def test_a_child_traceparent_keeps_the_trace_with_a_new_span_each_time():
    context = TraceContext.from_traceparent(TRACEPARENT)
    first, second = context.child_traceparent(), context.child_traceparent()
    assert CHILD.match(first) and CHILD.match(second) and first != second
    assert trace_context.is_valid(first)


def test_no_outbound_headers_outside_a_trace():
    assert trace_context.current() is None
    assert trace_context.outbound_headers() == {}


@pytest.fixture
def traced_app():
    app = FastAPI()
    seen = {}

    @app.get("/boom")
    async def boom():
        raise RuntimeError("boom")

    @app.get("/probe")
    async def probe():
        seen["correlation_id"] = trace_context.correlation_id()
        seen["outbound"] = trace_context.outbound_headers()
        return {"ok": True}

    app.add_middleware(UnhandledErrorMiddleware)
    app.add_middleware(TraceContextMiddleware)
    return TestClient(app), seen


def test_the_middleware_continues_the_callers_trace_and_returns_its_correlation_id(traced_app):
    client, seen = traced_app
    response = client.get("/probe", headers={"traceparent": TRACEPARENT})
    assert response.status_code == 200
    assert response.headers[CORRELATION_HEADER] == TRACE_ID
    assert seen["correlation_id"] == TRACE_ID
    assert CHILD.match(seen["outbound"]["traceparent"])
    assert trace_context.current() is None  # the trace ends with the request


def test_the_middleware_starts_a_trace_without_a_traceparent(traced_app):
    client, seen = traced_app
    response = client.get("/probe")
    correlation_id = response.headers[CORRELATION_HEADER]
    assert re.fullmatch(r"[0-9a-f]{32}", correlation_id) and correlation_id == seen["correlation_id"]
    assert client.get("/probe").headers[CORRELATION_HEADER] != correlation_id


def test_the_correlation_id_is_also_on_an_error_response(traced_app):
    client, _ = traced_app
    response = client.get("/missing", headers={"traceparent": TRACEPARENT})
    assert response.status_code == 404 and response.headers[CORRELATION_HEADER] == TRACE_ID


def test_an_unhandled_error_is_logged_in_the_trace_and_answered_with_its_correlation_id(traced_app, caplog):
    client, _ = traced_app
    seen = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(trace_context.correlation_id())
    logging.getLogger("app.telemetry.unhandled_error_middleware").addHandler(handler)
    try:
        response = client.get("/boom", headers={"traceparent": TRACEPARENT})
    finally:
        logging.getLogger("app.telemetry.unhandled_error_middleware").removeHandler(handler)
    assert response.status_code == 500 and response.headers[CORRELATION_HEADER] == TRACE_ID
    assert seen == [TRACE_ID]


def in_trace(coro_factory):
    """Run the coroutine with TRACEPARENT's trace current, as a request would."""
    async def go():
        token = trace_context.activate(TraceContext.from_traceparent(TRACEPARENT))
        try:
            return await coro_factory()
        finally:
            trace_context.deactivate(token)
    return asyncio.run(go())


def test_calls_to_gaia_carry_a_child_traceparent_on_sign_in_and_api_requests():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/v1/token":
            return httpx.Response(200, json={"access_token": "t-1", "expires_in": 3600})
        return httpx.Response(200, json={"data": {"type": "issue", "id": "1", "attributes": {
            "searchSemanticText": "x", "searchDesiredHash": None, "searchActualHash": None}}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = GaiaClient(http, GaiaAuth(http, "https://gaia.test/", "ares-client", "s3cret"))
    in_trace(lambda: client.get_search_state("issue", "1"))
    assert [r.url.path for r in requests] == ["/api/v1/token", "/api/v1/issue/1"]
    assert all(CHILD.match(r.headers["traceparent"]) for r in requests)


def test_calls_to_gaia_outside_a_trace_send_no_traceparent():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/v1/token":
            return httpx.Response(200, json={"access_token": "t-1", "expires_in": 3600})
        return httpx.Response(200, json={"data": {"type": "issue", "id": "1", "attributes": {}}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = GaiaClient(http, GaiaAuth(http, "https://gaia.test/", "ares-client", "s3cret"))
    asyncio.run(client.get_search_state("issue", "1"))
    assert all("traceparent" not in r.headers for r in requests)


def test_calls_to_mnemosyne_carry_a_child_traceparent():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "not_found", "facts": []})

    async def token_source(agent_id):
        return "agent-token"

    client = MnemosyneClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "http://mnemosyne.test",
                             token_source)
    in_trace(lambda: client.facts("model:Workspace", "user-7", "agent-1"))
    assert len(requests) == 1 and CHILD.match(requests[0].headers["traceparent"])
