# Coordinates persistent background job submission and management.

from hashlib import sha256
from typing import Any, ClassVar
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from evalarena.api.security_context import can_read, owner_id
from evalarena.database.connection import session_scope
from evalarena.database.models.job import Job
from evalarena.database.repositories.job_repository import (
    JobRepository,
)
from evalarena.jobs.dispatch import dispatch_one
from evalarena.jobs.job_status import JobStatus
from evalarena.telemetry import request_id, traceparent


class JobSubmissionError(RuntimeError):
    """A background job could not be published."""


class JobIdempotencyConflict(ValueError):
    """An idempotency key was reused for a different request."""


class JobService:
    # Restrict execution to approved background task types.
    TASK_REGISTRY: ClassVar[dict[str, str]] = {
        "worker_health": "evalarena.jobs.worker_health",
        "neural_training": "evalarena.jobs.train_neural_model",
        "classical_training": "evalarena.jobs.train_classical_model",
        "llm_fine_tuning": "evalarena.jobs.fine_tune_llm",
        "rag_evaluation": "evalarena.jobs.evaluate_rag",
        "agent_execution": "evalarena.jobs.execute_agents",
    }

    def submit_job(
        self,
        job_type: str,
        configuration: dict[str, Any],
        priority: int = 5,
        max_retries: int = 3,
        *,
        idempotency_key: str | None = None,
        scope: str = "",
        publish: bool = True,
    ) -> Job:

        if job_type not in self.TASK_REGISTRY:
            raise ValueError("Unsupported job type")
        if not 0 <= priority <= 9 or not 0 <= max_retries <= 10:
            raise ValueError("Invalid priority or retry budget")

        with session_scope() as session:
            repository = JobRepository(session)
            if idempotency_key is not None:
                token = sha256(f"{owner_id() or scope}\0{idempotency_key}".encode()).hexdigest()
                statement = (
                    insert(Job)
                    .values(
                        job_type=job_type,
                        configuration=configuration,
                        priority=priority,
                        max_retries=max_retries,
                        idempotency_token=token,
                        owner_id=owner_id(),
                    )
                    .on_conflict_do_nothing(index_elements=[Job.idempotency_token])
                    .returning(Job)
                )
                job = session.scalar(statement)
                if job is None:
                    old = session.scalars(select(Job).where(Job.idempotency_token == token)).one()
                    if (old.job_type, old.configuration, old.priority, old.max_retries) != (
                        job_type,
                        configuration,
                        priority,
                        max_retries,
                    ):
                        raise JobIdempotencyConflict("Idempotency key is already in use")
                    return old
            else:
                job = repository.create_job(job_type, configuration, priority, max_retries)
                job.owner_id = owner_id()
            job.request_id = request_id.get()
            job.traceparent = traceparent()
            session.flush()
            repository.mark_queued(job.id)
            job_id = job.id
        if publish:
            try:
                dispatch_one(self.TASK_REGISTRY, job_id)
            except Exception:
                raise JobSubmissionError(f"Task delivery could not be confirmed: {job_id}") from None

        return self.get_job(job_id)

    def get_job(self, job_id: UUID) -> Job:

        with session_scope() as session:
            repository = JobRepository(session)

            job = repository.get_job(job_id)

            if not can_read(job):
                raise LookupError("Job not found")

            return job

    def list_jobs(
        self,
        status: JobStatus | None = None,
        job_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[Job]:

        with session_scope() as session:
            repository = JobRepository(session)

            return repository.list_jobs(
                status=status,
                job_type=job_type,
                offset=offset,
                limit=limit,
            )

    def cancel_job(self, job_id: UUID) -> Job:

        with session_scope() as session:
            repository = JobRepository(session)

            return repository.request_cancellation(job_id, check_owner=True)
