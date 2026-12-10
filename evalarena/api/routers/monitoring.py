# Exposes readiness and aggregate measurements from actual API and database activity.

from hmac import compare_digest
from os import getenv

import psutil
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, CollectorRegistry, generate_latest
from prometheus_client.core import GaugeMetricFamily
from sqlalchemy import func, select

from evalarena.api.access import redis_client
from evalarena.api.routers.platform import database_ok, redis_status, system_status
from evalarena.api.security import settings, signing_key
from evalarena.api.security_context import visible_to_principal
from evalarena.database.connection import session_scope
from evalarena.database.models import AgentRun, Benchmark, EvaluationMetric, Experiment, TrainingRun
from evalarena.database.models.job import Job
from evalarena.telemetry import REQUEST_DURATION, REQUESTS

router = APIRouter(tags=["Observability"])


@router.get("/health/live")
def liveness() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/health/ready")
def readiness() -> JSONResponse:
    try:
        signing_key()
        redis_up, _ = redis_status()
        ready = database_ok() and redis_up and redis_client(settings().auth_redis_url).ping()
    except Exception:
        ready = False
    return JSONResponse(
        {"status": "ready" if ready else "unavailable"}, status_code=200 if ready else 503
    )


def http_summary() -> dict:
    counts = [
        sample
        for metric in REQUESTS.collect()
        for sample in metric.samples
        if sample.name.endswith("_total")
    ]
    requests = sum(sample.value for sample in counts)
    errors = sum(sample.value for sample in counts if sample.labels["status"].startswith("5"))
    seconds = sum(
        sample.value
        for metric in REQUEST_DURATION.collect()
        for sample in metric.samples
        if sample.name.endswith("_sum")
    )
    return {
        "requests": int(requests),
        "error_rate": errors / requests if requests else None,
        "request_latency_ms": seconds / requests * 1000 if requests else None,
    }


def job_summary() -> dict:
    with session_scope() as session:
        inventory = list(
            session.execute(
                visible_to_principal(
                    select(
                        Job.job_type,
                        Job.status,
                        func.count(Job.id),
                        func.avg(func.extract("epoch", Job.finished_at - Job.started_at)),
                        func.sum(func.greatest(0, Job.attempt_count - 1)),
                    ).group_by(Job.job_type, Job.status),
                    Job,
                )
            )
        )
        work = (
            ("training", select(func.avg(TrainingRun.training_seconds)).join(Experiment), Experiment),
            (
                "rag_evaluation",
                select(func.avg(EvaluationMetric.value) / 1000)
                .join(Experiment)
                .where(
                    Experiment.experiment_type == "rag_evaluation",
                    EvaluationMetric.name == "latency_ms",
                ),
                Experiment,
            ),
            ("agent_execution", select(func.avg(AgentRun.duration_ms) / 1000), AgentRun),
            (
                "benchmark_inference",
                select(func.avg(Benchmark.average_latency_ms) / 1000).join(Experiment),
                Experiment,
            ),
        )
        durations = {
            label: session.scalar(visible_to_principal(statement, model))
            for label, statement, model in work
        }
    completed = sum(count for _, state, count, _, _ in inventory if state == "completed")
    failures = sum(count for _, state, count, _, _ in inventory if state == "failed")
    return {
        "inventory": inventory,
        "job_durations": {
            kind: float(mean)
            for kind, status, _, mean, _ in inventory
            if status == "completed" and mean is not None
        },
        "workload_durations": {
            kind: float(value) for kind, value in durations.items() if value is not None
        },
        "retries": sum(retries for *_, retries in inventory),
        "cancellations": sum(count for _, state, count, _, _ in inventory if state == "cancelled"),
        "failure_rate": failures / (completed + failures) if completed + failures else None,
        "success_rate": completed / (completed + failures) if completed + failures else None,
    }


@router.get("/api/v1/platform/metrics-summary")
def metrics_summary() -> dict:
    values = job_summary()
    values.pop("inventory")
    return values


class PlatformCollector:
    def collect(self):
        health = system_status()
        for name in ("postgresql", "redis"):
            yield GaugeMetricFamily(
                f"evalarena_{name}_up", f"{name} connectivity", value=int(health[name])
            )
        for key, suffix in (("workers", "worker_responses"), ("queue_depth", "broker_queue_depth")):
            if health[key] is not None:
                yield GaugeMetricFamily(
                    f"evalarena_{suffix}", key.replace("_", " ").capitalize(), value=health[key]
                )
        try:
            process = psutil.Process()
            yield GaugeMetricFamily(
                "evalarena_api_memory_bytes", "API resident memory", value=process.memory_info().rss
            )
            cpu = process.cpu_times()
            yield GaugeMetricFamily(
                "evalarena_api_cpu_seconds", "API CPU seconds since start", value=cpu.user + cpu.system
            )
        except (OSError, psutil.Error):
            pass
        try:
            values = job_summary()
        except Exception:
            yield GaugeMetricFamily(
                "evalarena_job_metrics_up", "Persisted job metrics are available", value=0
            )
            return
        yield GaugeMetricFamily(
            "evalarena_job_metrics_up", "Persisted job metrics are available", value=1
        )
        jobs = GaugeMetricFamily(
            "evalarena_jobs", "Persisted jobs by workload and state", labels=["workload", "status"]
        )
        for workload, status, count, _, _ in values["inventory"]:
            jobs.add_metric([workload, status], count)
        yield jobs
        for key, help_text in (
            ("job_durations", "Mean elapsed time for completed jobs"),
            ("workload_durations", "Mean measured workload duration"),
        ):
            duration = GaugeMetricFamily(f"evalarena_{key}_seconds", help_text, labels=["workload"])
            for workload, value in values[key].items():
                duration.add_metric([workload], value)
            yield duration
        for key in ("retries", "cancellations", "success_rate", "failure_rate"):
            if values[key] is not None:
                yield GaugeMetricFamily(
                    f"evalarena_job_{key}", f"Persisted job {key.replace('_', ' ')}", value=values[key]
                )


platform_registry = CollectorRegistry()
platform_registry.register(PlatformCollector())


@router.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request) -> Response:
    token = getenv("EVALARENA_METRICS_TOKEN")
    authorization = request.headers.get("authorization", "")
    if token and not compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        return Response(status_code=401)
    return Response(
        generate_latest(REGISTRY) + generate_latest(platform_registry), media_type=CONTENT_TYPE_LATEST
    )
