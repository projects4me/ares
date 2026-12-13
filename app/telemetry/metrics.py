"""
Metrics for Ares, exported over OTLP/HTTP to the OpenTelemetry Collector.

Metrics are on only when OTEL_EXPORTER_OTLP_ENDPOINT is set: without it nothing is imported
from the OpenTelemetry SDK and Ares runs as before. The exporter reads the standard OTEL_*
variables itself (endpoint, headers, timeout); OTEL_METRIC_EXPORT_INTERVAL sets how often
metrics are pushed (milliseconds, the SDK default 60000).

HTTP server metrics use the names of Gaia's derived metrics, so one dashboard covers both:
  p4m_http_server_requests                  counter    (the metrics store adds _total)
  p4m_http_server_request_duration_seconds  histogram  in seconds
each with the attributes route (the route template), method and status.
Model-call metrics are in app.telemetry.genai.
"""

import logging
import os
from typing import Optional, Protocol

from app.telemetry import genai

logger = logging.getLogger(__name__)

SERVICE_NAME = "ares"
ENDPOINT_VARIABLE = "OTEL_EXPORTER_OTLP_ENDPOINT"
METER_NAME = "app.telemetry"
REQUESTS = "p4m_http_server_requests"
DURATION = "p4m_http_server_request_duration_seconds"


class Meter(Protocol):
    """The part of an OpenTelemetry meter the metrics use."""

    def create_counter(self, name: str, unit: str = "", description: str = ""): ...

    def create_histogram(self, name: str, unit: str = "", description: str = ""): ...


class HttpServerMetrics:
    """Records one served HTTP request: its count and duration by route template, method and status."""

    def __init__(self, meter: Meter):
        self._requests = meter.create_counter(REQUESTS, unit="1", description="HTTP requests served")
        self._duration = meter.create_histogram(DURATION, unit="s", description="HTTP request duration")

    def record(self, route: str, method: str, status: int, seconds: float) -> None:
        attributes = {"route": route, "method": method, "status": str(status)}
        self._requests.add(1, attributes)
        self._duration.record(seconds, attributes)


class Telemetry:
    """The meter provider Ares exports with, and the instruments made from it."""

    def __init__(self, provider, http_server: HttpServerMetrics):
        self._provider = provider
        self.http_server = http_server

    def shutdown(self) -> None:
        """Push what is left and stop the exporter."""
        try:
            self._provider.shutdown()
        except Exception:
            logger.exception("Could not shut down the metrics exporter")


def endpoint_configured() -> bool:
    return bool(os.getenv(ENDPOINT_VARIABLE, "").strip())


def create_from_env() -> Optional[Telemetry]:
    """The metrics exporter when OTEL_EXPORTER_OTLP_ENDPOINT is set, else None (metrics off)."""
    if not endpoint_configured():
        return None
    try:
        # Imported here so that Ares without an endpoint never loads the SDK.
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource

        reader = PeriodicExportingMetricReader(OTLPMetricExporter())
        resource = Resource.create({"service.name": SERVICE_NAME})
        provider = MeterProvider(metric_readers=[reader], resource=resource)
    except Exception:
        # Metrics are optional: a broken SDK or exporter setting must not stop Ares.
        logger.exception("Could not start the metrics exporter; metrics are off")
        return None
    logger.info("Exporting metrics over OTLP/HTTP")
    meter = provider.get_meter(METER_NAME)
    genai.install(genai.GenAIMetrics(meter))
    return Telemetry(provider, HttpServerMetrics(meter))
