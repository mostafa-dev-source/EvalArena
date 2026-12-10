# Supplies scoped workspace totals and live infrastructure status to the dashboard.

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import monotonic

from fastapi import APIRouter
from sqlalchemy import func, select, text

from evalarena.api.access import redis_client
from evalarena.api.security_context import visible_to_principal
from evalarena.database.connection import session_scope
from evalarena.database.models import Dataset, EvaluationMetric, Experiment, Model
from evalarena.database.models.job import Job
from evalarena.jobs.celery_app import celery_app
from evalarena.jobs.config import get_job_settings

router = APIRouter(prefix="/api/v1/platform", tags=["Platform"])
snapshot_lock = Lock()
snapshot: dict = {}
snapshot_expiry = 0.0


@router.get("/overview")
def overview() -> dict:
    with session_scope() as session:
        jobs = dict(
            session.execute(
                visible_to_principal(
                    select(Job.status, func.count()).group_by(Job.status),
                    Job,
                )
            ).all()
        )
        counts = {
            "models": session.scalar(select(func.count()).select_from(Model)),
            "datasets": session.scalar(
                visible_to_principal(
                    select(func.count()).select_from(Dataset),
                    Dataset,
                    shared=True,
                )
            ),
            "experiments": session.scalar(
                visible_to_principal(
                    select(func.count()).select_from(Experiment),
                    Experiment,
                )
            ),
            "evaluations": session.scalar(
                visible_to_principal(
                    select(func.count(EvaluationMetric.id)).join(Experiment),
                    Experiment,
                )
            ),
            "jobs": sum(jobs.values()),
        }
    return {"counts": counts, "job_statuses": jobs}


def database_ok() -> bool:
    try:
        with session_scope() as session:
            return session.scalar(text("SELECT 1")) == 1
    except Exception:
        return False


def redis_status() -> tuple[bool, int | None]:
    try:
        broker = redis_client(get_job_settings().redis_broker_url)
        queue = celery_app.conf.task_default_queue
        pipeline = broker.pipeline(transaction=False)
        pipeline.ping()
        for priority in range(10):
            pipeline.llen(f"{queue}:{priority}" if priority else queue)
        pong, *counts = pipeline.execute()
        return bool(pong), sum(counts)
    except Exception:
        return False, None


def worker_count() -> int | None:
    try:
        return len(celery_app.control.ping(timeout=1))
    except Exception:
        return None


@router.get("/status")
def system_status() -> dict:
    global snapshot, snapshot_expiry
    with snapshot_lock:
        if monotonic() < snapshot_expiry:
            return snapshot
        with ThreadPoolExecutor(max_workers=3) as executor:
            db = executor.submit(database_ok)
            broker = executor.submit(redis_status)
            workers = executor.submit(worker_count)
            redis_up, depth = broker.result()
            snapshot = {
                "api": True,
                "postgresql": db.result(),
                "redis": redis_up,
                "workers": workers.result(),
                "queue_depth": depth,
            }
        snapshot_expiry = monotonic() + 8
        return snapshot


@router.get("/dashboard-status", include_in_schema=False)
def dashboard_status() -> dict:
    from evalarena.api.routers.monitoring import http_summary

    return {**system_status(), **http_summary()}
