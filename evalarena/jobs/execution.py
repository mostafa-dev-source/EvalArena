# Coordinates worker attempts and atomically persists the owning job's outcome.

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from threading import Event, Thread
from typing import TypeVar
from uuid import UUID

import httpx
from pydantic import BaseModel
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from evalarena.api.security_context import worker_owner
from evalarena.database.connection import session_scope
from evalarena.database.models.job import Job
from evalarena.database.repositories import AgentRunRepository
from evalarena.database.repositories.job_repository import InactiveJobAttemptError, JobRepository
from evalarena.database.services.experiment_service import (
    ExperimentMeasurements,
    ExperimentPersistenceService,
    ExperimentSpecification,
)
from evalarena.jobs.config import get_job_settings
from evalarena.jobs.job_status import JobStatus
from evalarena.jobs.progress import JobCancellationError, TrainingProgressReporter
from evalarena.telemetry import job_span

logger = logging.getLogger(__name__)
Result = TypeVar("Result", bound=BaseModel | dict)


def finish_unsuccessful(session: Session, job_id: UUID, attempt: int, *, transient: bool) -> str:
    repository = JobRepository(session)
    current = repository.lock_running_attempt(job_id, attempt)
    if transient and current.experiment_id is None and current.agent_run_id is None:
        return repository.schedule_retry(job_id, attempt).status
    job = repository.fail_job(job_id, attempt)
    cancelled = job.status == JobStatus.CANCELLED
    if job.experiment_id is not None:
        persistence = ExperimentPersistenceService(lambda: nullcontext(session))
        (persistence.cancel if cancelled else persistence.fail)(job.experiment_id)
    if job.agent_run_id is not None:
        AgentRunRepository(session).update_status(
            job.agent_run_id,
            "cancelled" if cancelled else "failed",
        )
    return job.status


def active_job(session: Session, job_id: UUID, attempt: int) -> Job:
    job = JobRepository(session).lock_running_attempt(job_id, attempt)
    if job.cancellation_requested:
        raise JobCancellationError("Job cancellation requested")
    return job


class JobExperimentPersistence(ExperimentPersistenceService):
    def __init__(self, job_id: UUID, attempt: int) -> None:
        super().__init__()
        self.job_id = job_id
        self.attempt = attempt

    def execute_with_id(
        self,
        specification: ExperimentSpecification,
        operation: Callable[[UUID], tuple[Result, ExperimentMeasurements]],
    ) -> tuple[UUID, Result]:
        with session_scope() as session:
            # Catalog contention must leave the job row available to the recovery process.
            experiment_id = ExperimentPersistenceService(lambda: nullcontext(session)).start(
                specification
            )
            job = active_job(session, self.job_id, self.attempt)
            if job.experiment_id is not None:
                raise ValueError("An experiment is already registered for this job")
            job.experiment_id = experiment_id

        response, measurements = operation(experiment_id)
        result = response.model_dump(mode="json") if isinstance(response, BaseModel) else dict(response)
        result["experiment_id"] = experiment_id.hex
        with session_scope() as session:
            active_job(session, self.job_id, self.attempt)
            ExperimentPersistenceService(lambda: nullcontext(session)).complete(
                experiment_id, measurements
            )
            JobRepository(session).complete_job(self.job_id, result, self.attempt)
        logger.info("Experiment and job committed", extra={"experiment_id": str(experiment_id)})
        return experiment_id, response


@contextmanager
def keep_heartbeat(job_id: UUID, attempt: int) -> Iterator[None]:
    stop = Event()

    def heartbeat() -> None:
        while not stop.wait(get_job_settings().heartbeat_interval_seconds):
            try:
                with session_scope() as session:
                    JobRepository(session).update_heartbeat(job_id, attempt)
            except InactiveJobAttemptError:
                return
            except Exception as error:
                logger.warning(
                    "Job heartbeat unavailable",
                    extra={
                        "job_id": str(job_id),
                        "error_type": type(error).__name__,
                    },
                )

    worker = Thread(target=heartbeat, name="job-heartbeat", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()


def run_job(
    identifier: UUID,
    job_type: str,
    task_id: str | None,
    operation: Callable[[Job, TrainingProgressReporter], None],
    *,
    failure_message: str = "Background execution failed",
) -> dict[str, str]:
    outcome = {"job_id": str(identifier)}
    job = None
    try:
        with session_scope() as session:
            job = JobRepository(session).claim_job(identifier, job_type=job_type, task_id=task_id)
        if job is None:
            return {**outcome, "status": "skipped"}
        with (
            keep_heartbeat(identifier, job.attempt_count),
            worker_owner(job.owner_id),
            job_span(identifier, job.request_id, job.traceparent, job_type, job.attempt_count),
        ):
            reporter = TrainingProgressReporter(identifier, job.attempt_count)
            reporter.check_cancellation()
            operation(job, reporter)
            logger.info(
                "Job operation finished", extra={"job_type": job_type, "attempt": job.attempt_count}
            )
        with session_scope() as session:
            current = session.get(Job, identifier)
            outcome["status"] = current.status
            if current.experiment_id is not None:
                outcome["experiment_id"] = current.experiment_id.hex
            if current.agent_run_id is not None:
                outcome["agent_run_id"] = current.agent_run_id.hex
        return outcome
    except InactiveJobAttemptError:
        return {**outcome, "status": "skipped"}
    except Exception as error:
        if job is not None:
            try:
                with session_scope() as session:
                    status = finish_unsuccessful(
                        session,
                        identifier,
                        job.attempt_count,
                        transient=isinstance(error, (OperationalError, httpx.TransportError)),
                    )
            except InactiveJobAttemptError:
                return {**outcome, "status": "skipped"}
            except Exception as persistence_error:
                logger.error(
                    "Job finalization unavailable",
                    extra={
                        "job_id": str(identifier),
                        "error_type": type(persistence_error).__name__,
                    },
                )
            else:
                if status in (JobStatus.CANCELLED, JobStatus.RETRYING):
                    return {**outcome, "status": status}
        logger.error(
            "Job execution failed",
            extra={
                "job_id": str(identifier),
                "error_type": type(error).__name__,
                "request_id": job.request_id if job is not None else None,
            },
        )
        raise RuntimeError(failure_message) from None
