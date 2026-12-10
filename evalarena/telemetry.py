# Correlates API, job, and experiment events without recording request payloads.

import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import Request
from fastapi.responses import JSONResponse
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from prometheus_client import Counter, Histogram
from starlette.types import ASGIApp, Receive, Scope, Send

REQUESTS = Counter("evalarena_http_requests", "Completed HTTP requests", ["method", "route", "status"])
REQUEST_DURATION = Histogram(
    "evalarena_http_request_duration_seconds", "HTTP request duration", ["route"]
)
INFERENCE = Histogram("evalarena_inference_duration_seconds", "Inference request duration", ["workload"])
request_id: ContextVar[str | None] = ContextVar("evalarena_request_id", default=None)
job_id: ContextVar[str | None] = ContextVar("evalarena_job_id", default=None)
logger = logging.getLogger("evalarena.telemetry")
propagator = TraceContextTextMapPropagator()
tracer_lock = Lock()
tracer_provider: TracerProvider | None = None
SAFE_LOG_FIELDS = (
    "actor_id",
    "job_id",
    "experiment_id",
    "agent_run_id",
    "request_id",
    "status",
    "route",
    "method",
    "duration_ms",
    "error_type",
    "attempt",
    "job_type",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        context = trace.get_current_span().get_span_context()
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in SAFE_LOG_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                entry[field] = value
        if request_id.get():
            entry["request_id"] = request_id.get()
        if job_id.get():
            entry["job_id"] = job_id.get()
        if context.is_valid:
            entry["trace_id"] = format(context.trace_id, "032x")
            entry["span_id"] = format(context.span_id, "016x")
        return json.dumps(entry, default=str, separators=(",", ":"))


def configure_logging() -> None:
    app_logger = logging.getLogger("evalarena")
    if not app_logger.handlers:
        stream = logging.StreamHandler()
        stream.setFormatter(JsonFormatter())
        app_logger.addHandler(stream)
        app_logger.setLevel(os.getenv("EVALARENA_LOG_LEVEL", "INFO"))


def tracer():
    global tracer_provider
    with tracer_lock:
        if tracer_provider is None:
            tracer_provider = TracerProvider(
                resource=Resource.create(
                    {
                        "service.name": os.getenv("OTEL_SERVICE_NAME", "evalarena"),
                    }
                )
            )
            if os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
                from opentelemetry.sdk.trace.export import BatchSpanProcessor

                tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        return tracer_provider.get_tracer("evalarena")


def traceparent() -> str | None:
    carrier: dict[str, str] = {}
    propagator.inject(carrier)
    return carrier.get("traceparent")


@contextmanager
def job_span(
    identifier: UUID, correlation: str | None, parent: str | None, workload: str, attempt: int
) -> Iterator[None]:
    configure_logging()
    request_token = request_id.set(correlation)
    job_token = job_id.set(str(identifier))
    try:
        carrier = {"traceparent": parent} if parent else {}
        with tracer().start_as_current_span(
            "job.execute",
            context=propagator.extract(carrier),
            record_exception=False,
            set_status_on_exception=False,
            attributes={"evalarena.job.type": workload, "evalarena.job.attempt": attempt},
        ):
            yield
    finally:
        job_id.reset(job_token)
        request_id.reset(request_token)


async def observe_request(request: Request, call_next):
    # Fresh server IDs keep untrusted header values out of structured logs.
    configure_logging()
    identifier = uuid4().hex
    token = request_id.set(identifier)
    start = perf_counter()
    method = (
        request.method
        if request.method in {"GET", "POST", "PATCH", "DELETE", "HEAD", "OPTIONS", "PUT"}
        else "OTHER"
    )
    try:
        with tracer().start_as_current_span(
            "http.request", record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                response = await call_next(request)
            except Exception as error:
                logger.error("HTTP request failed", extra={"error_type": type(error).__name__})
                response = JSONResponse({"detail": "Internal service error"}, status_code=500)
            route = getattr(request.scope.get("route"), "path", "unmatched")
            seconds = perf_counter() - start
            response.headers["X-Request-ID"] = identifier
            if route != "/metrics":
                REQUESTS.labels(method, route, str(response.status_code)).inc()
                REQUEST_DURATION.labels(route).observe(seconds)
            if response.status_code < 400 and route in {"/api/v1/llm/generate", "/api/v1/rag/query"}:
                INFERENCE.labels("llm" if "/llm/" in route else "rag").observe(seconds)
            span.set_attributes(
                {
                    "http.request.method": method,
                    "http.route": route,
                    "http.response.status_code": response.status_code,
                }
            )
            logger.info(
                "HTTP request completed",
                extra={
                    "route": route,
                    "method": method,
                    "status": response.status_code,
                    "duration_ms": round(seconds * 1000, 2),
                },
            )
            return response
    finally:
        request_id.reset(token)


class RequestSizeLimit:
    def __init__(self, app: ASGIApp, limit: int = 131072):
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in {"POST", "PATCH", "PUT"}:
            await self.app(scope, receive, send)
            return
        messages = []
        size = 0
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > self.limit:
                await JSONResponse({"detail": "Request body is too large"}, status_code=413)(
                    scope, receive, send
                )
                return
            if not message.get("more_body", False):
                break
        buffered = iter(messages)

        async def replay():
            message = next(buffered, None)
            return message if message is not None else await receive()

        await self.app(scope, replay, send)
