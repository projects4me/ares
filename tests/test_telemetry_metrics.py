"""HTTP server metrics: off without OTEL_EXPORTER_OTLP_ENDPOINT, and each request recorded by route template,
method and status through the middleware."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.telemetry import metrics
from app.telemetry.http_metrics_middleware import UNMATCHED, HttpMetricsMiddleware
from app.telemetry.metrics import DURATION, REQUESTS, HttpServerMetrics


class FakeInstrument:
    def __init__(self):
        self.calls = []

    def add(self, value, attributes):
        self.calls.append((value, attributes))

    def record(self, value, attributes):
        self.calls.append((value, attributes))


class FakeMeter:
    def __init__(self):
        self.instruments = {}

    def create_counter(self, name, unit="", description=""):
        return self.instruments.setdefault(name, FakeInstrument())

    def create_histogram(self, name, unit="", description=""):
        return self.instruments.setdefault(name, FakeInstrument())


def test_metrics_are_off_without_an_endpoint(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert metrics.create_from_env() is None
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "  ")
    assert metrics.create_from_env() is None


def test_the_app_runs_without_an_endpoint(client):
    # the shared app fixture is built without OTEL_EXPORTER_OTLP_ENDPOINT
    response = client.get("/")
    assert response.status_code == 200
    assert "X-Correlation-Id" in response.headers


def test_metrics_export_over_otlp_when_an_endpoint_is_set(monkeypatch):
    pytest.importorskip("opentelemetry.sdk.metrics")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "600000")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    telemetry = metrics.create_from_env()
    assert telemetry is not None
    telemetry.http_server.record("/health", "GET", 200, 0.01)
    telemetry.shutdown()  # the export to the closed port fails and is only logged


def test_a_failing_exporter_setup_turns_metrics_off_instead_of_stopping_ares(monkeypatch):
    pytest.importorskip("opentelemetry.sdk.metrics")
    import opentelemetry.exporter.otlp.proto.http.metric_exporter as exporter

    def broken(*args, **kwargs):
        raise ValueError("bad exporter setting")

    monkeypatch.setattr(exporter, "OTLPMetricExporter", broken)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    assert metrics.create_from_env() is None


@pytest.fixture
def measured():
    meter = FakeMeter()
    app = FastAPI()

    @app.get("/docs/{doc_id}")
    async def doc(doc_id: str):
        return {"id": doc_id}

    @app.get("/boom")
    async def boom():
        raise RuntimeError("boom")

    app.add_middleware(HttpMetricsMiddleware, metrics=HttpServerMetrics(meter))
    return TestClient(app, raise_server_exceptions=False), meter


def test_a_request_is_counted_and_timed_by_route_template_method_and_status(measured):
    client, meter = measured
    client.get("/docs/1")
    client.get("/docs/2")
    attributes = {"route": "/docs/{doc_id}", "method": "GET", "status": "200"}
    assert meter.instruments[REQUESTS].calls == [(1, attributes), (1, attributes)]
    durations = meter.instruments[DURATION].calls
    assert [a for _, a in durations] == [attributes, attributes]
    assert all(seconds >= 0 for seconds, _ in durations)


def test_an_unmatched_path_and_a_failing_route_are_recorded(measured):
    client, meter = measured
    client.get("/nowhere/42")
    client.get("/boom")
    assert [a for _, a in meter.instruments[REQUESTS].calls] == [
        {"route": UNMATCHED, "method": "GET", "status": "404"},
        {"route": "/boom", "method": "GET", "status": "500"},
    ]


def test_a_non_standard_method_is_recorded_as_other(measured):
    client, meter = measured
    client.request("BREW", "/docs/1")
    assert meter.instruments[REQUESTS].calls[0][1]["method"] == "_OTHER"
