# Executes worker diagnostics and persists background job results.

from datetime import UTC, datetime
from uuid import UUID

from evalarena.database.connection import session_scope
from evalarena.database.repositories.job_repository import (
    JobRepository,
)
from evalarena.jobs.celery_app import celery_app


@celery_app.task(name="evalarena.jobs.worker_health", bind=True)
def check_worker_health(
    task,
    job_id: str | None = None,
) -> dict[str, str]:

    result = {
        "service": "evalarena-worker",
        "status": "healthy",
        "timestamp": datetime.now(UTC).isoformat(),
    }

    # Preserve compatibility with the original health check.
    if job_id is None:
        return result

    try:
        identifier = UUID(job_id)
    except (AttributeError, TypeError, ValueError):
        raise ValueError("Invalid worker health job ID") from None

    try:
        with session_scope() as session:
            repository = JobRepository(session)
            job = repository.claim_job(identifier, job_type="worker_health", task_id=task.request.id)
            if job is None:
                return {"status": "skipped"}
            job = repository.complete_job(identifier, result, job.attempt_count)
    except Exception:
        raise RuntimeError("Background worker health check failed") from None

    return {
        "job_id": job_id,
        "status": job.status,
    }
