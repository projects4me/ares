"""
Main FastAPI application module.

This module serves as the entry point for the LLM API application. It creates
and configures the FastAPI application instance, sets up debugging capabilities
conditionally based on LOG_LEVEL environment variable, and provides the foundation
for the API server.

The application is designed to provide AI-powered services through a RESTful
API interface, with support for health checks and issue planning functionality.
It includes debugpy integration for remote debugging capabilities during development,
but only when LOG_LEVEL is set to 'debug'.

The application includes five router modules:
- health: Provides health check endpoints for monitoring service status
- planissue: Provides AI-powered issue planning functionality
- docs: Provides AI help for the Docs editor (ask, complete, review)
- embeddings: Turns texts into search vectors with the in-process embedding model
- clio: Queues the Docs AI requests Gaia accepted for Clio

Telemetry (app.telemetry): logs are JSON lines with the request's correlation id, each request
continues the caller's traceparent, and HTTP request metrics go out over OTLP when
OTEL_EXPORTER_OTLP_ENDPOINT is set.

The lifespan also runs semantic search indexing (app.services.search_sync) and the Clio
request runner (app.services.clio_runner) with its proactive trigger (app.services.clio_proactive_trigger)
when they are configured.

Author:
    Rana Nouman <ranamnouman@gmail.com>
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from app.dependencies import get_embedding_adapter_or_none
from app.factories.clio_factory import ClioFactory
from app.factories.clio_proactive_factory import ClioProactiveFactory
from app.factories.search_sync_factory import SearchSyncFactory
from app.routers import clio, docs, embeddings, health, planissue
from app.services.ai_call import AIProviderError
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.embedding_service import EmbeddingUnavailableError
from app.telemetry import json_logging, metrics
from app.telemetry.http_metrics_middleware import HttpMetricsMiddleware
from app.telemetry.trace_middleware import TraceContextMiddleware
from app.telemetry.unhandled_error_middleware import UnhandledErrorMiddleware

# LOG_LEVEL sets the root log level; "debug" also starts debugpy (below)
log_level = os.getenv("LOG_LEVEL", "info").lower()
json_logging.install(log_level)
logger = logging.getLogger(__name__)
telemetry = metrics.create_from_env()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the embedding model in the background: the API starts at once and /embeddings answers 503 until it is ready.
    Semantic search indexing starts once the model is loaded, and the Clio runner and its proactive trigger at once,
    when they are configured."""
    adapter = await get_embedding_adapter_or_none()
    load = asyncio.create_task(adapter.load()) if adapter else None
    search_sync = SearchSyncFactory.create_search_sync(adapter)
    if search_sync:
        search_sync.start(load)
    ledger = ProactiveLedger()  # shared by the proactive trigger and the proactive handler
    clio_runner = ClioFactory.create_clio_runner(ledger=ledger)
    if clio_runner:
        clio_runner.start()
    app.state.clio = clio_runner
    proactive = ClioProactiveFactory.create_trigger(clio_runner, ledger)
    if proactive:
        proactive.start()
    try:
        yield
    finally:
        app.state.clio = None
        try:
            if proactive:
                await proactive.stop()
        except Exception:
            logger.exception("Could not stop Clio's proactive trigger")
        try:
            if clio_runner:
                await clio_runner.stop()
        except Exception:
            logger.exception("Could not stop Clio")
        try:
            if search_sync:
                await search_sync.stop()
        finally:
            if load and not load.done():
                load.cancel()
            if telemetry:
                telemetry.shutdown()


# Create FastAPI instance
app = FastAPI(
    title="LLM API",
    description="A simple FastAPI LLM application",
    version="1.0.0",
    lifespan=lifespan
)

# Conditionally enable debugging based on LOG_LEVEL
if log_level == "debug":
    import debugpy
    # listen for debugpy
    debugpy.listen(("0.0.0.0", 5678))
    print("Debug mode enabled. Waiting for debugger to attach...")

# Include routers
app.include_router(health.router)
app.include_router(planissue.router)
app.include_router(docs.router)
app.include_router(embeddings.router)
app.include_router(clio.router)

# The last middleware added runs first: the trace is set before the metrics middleware runs, and
# an unhandled error is answered inside both.
app.add_middleware(UnhandledErrorMiddleware)
if telemetry:
    app.add_middleware(HttpMetricsMiddleware, metrics=telemetry.http_server)
app.add_middleware(TraceContextMiddleware)


@app.exception_handler(AIProviderError)
async def ai_provider_error_handler(request: Request, exc: AIProviderError) -> JSONResponse:
    """A failed or unusable provider reply is a bad gateway, never an empty result."""
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": str(exc)})


@app.exception_handler(EmbeddingUnavailableError)
async def embedding_unavailable_handler(request: Request, exc: EmbeddingUnavailableError) -> JSONResponse:
    """No vector is better than a fake one: an unloaded or failing model is a 503."""
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)})
