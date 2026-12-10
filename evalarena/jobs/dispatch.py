# Publishes due jobs and reconciles expired execution attempts.

import logging
from datetime import UTC, datetime, timedelta
from threading import Event
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError

from evalarena.database.connection import session_scope
from evalarena.database.models.job import Job
from evalarena.jobs.celery_app import celery_app
from evalarena.jobs.config import get_job_settings
from evalarena.jobs.job_status import JobStatus

logger = logging.getLogger(__name__)
WAITING = (JobStatus.QUEUED.value, JobStatus.RETRYING.value)


def reserve_dispatch(job_id: UUID | None) -> tuple[UUID, str, str, int, int] | None:
    now = datetime.now(UTC)
    with session_scope() as session:
        query = select(Job).where(Job.status.in_(WAITING), Job.dispatch_after <= now)
        if job_id is not None:
            query = query.where(Job.id == job_id)
        job = session.scalar(
            query.order_by(Job.priority, Job.created_at).limit(1).with_for_update(skip_locked=True)
        )
        if job is None:
            return None
        job.dispatch_count += 1
        job.dispatch_after = now + timedelta(seconds=30)
        return job.id, job.task_id, job.job_type, job.priority, job.dispatch_count


def dispatch_one(registry: dict[str, str], job_id: UUID | None = None) -> bool:
    delivery = reserve_dispatch(job_id)
    if delivery is None:
        return False
    identifier, task_id, job_type, priority, count = delivery
    try:
        options = {} if priority == 5 else {"priority": priority}
        celery_app.send_task(
            registry[job_type], kwargs={"job_id": str(identifier)}, task_id=task_id, **options
        )
    except Exception:
        defer_dispatch(identifier, task_id, count, min(60, 2 ** min(count, 6)))
        raise
    defer_dispatch(identifier, task_id, count, get_job_settings().dispatch_recheck_seconds)
    return True


def defer_dispatch(job_id: UUID, task_id: str, count: int, delay: int) -> None:
    with session_scope() as session:
        session.execute(
            update(Job)
            .where(
                Job.id == job_id,
                Job.task_id == task_id,
                Job.dispatch_count == count,
                Job.status.in_(WAITING),
            )
            .values(dispatch_after=datetime.now(UTC) + timedelta(seconds=delay))
        )


def recover_expired_jobs() -> int:
    # Import here so the dispatch process never loads model or worker state.
    from evalarena.jobs.execution import finish_unsuccessful

    cutoff = datetime.now(UTC) - timedelta(seconds=get_job_settings().stale_after_seconds)
    with session_scope() as session:
        jobs = list(
            session.scalars(
                select(Job)
                .where(
                    Job.status == JobStatus.RUNNING.value,
                    Job.heartbeat_at < cutoff,
                )
                .order_by(Job.heartbeat_at)
                .limit(20)
                .with_for_update(skip_locked=True)
            )
        )
        for job in jobs:
            finish_unsuccessful(session, job.id, job.attempt_count, transient=True)
        return len(jobs)


def serve(stop: Event) -> None:
    from evalarena.jobs.job_service import JobService

    while not stop.is_set():
        try:
            recover_expired_jobs()
            for _ in range(20):
                if stop.is_set() or not dispatch_one(JobService.TASK_REGISTRY):
                    break
        except (SQLAlchemyError, RuntimeError) as error:
            logger.warning("Job dispatcher unavailable (%s)", type(error).__name__)
        except Exception as error:
            logger.warning("Job publishing deferred (%s)", type(error).__name__)
        stop.wait(get_job_settings().dispatch_poll_seconds)
