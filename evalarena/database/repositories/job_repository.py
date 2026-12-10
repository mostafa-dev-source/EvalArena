# Manages persistent background jobs and execution claims.

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from evalarena.api.security_context import can_read, visible_to_principal

from evalarena.database.models.job import Job
from evalarena.database.repositories.base_repository import (
    BaseRepository,
)
from evalarena.jobs.job_status import (
    ALLOWED_JOB_TRANSITIONS,
    TERMINAL_JOB_STATUSES,
    JobStatus,
)


class InactiveJobAttemptError(ValueError):
    """The worker no longer owns an active attempt for this job."""


class JobRepository(BaseRepository[Job]):

    def __init__(self, session: Session):
        super().__init__(session, Job)

    def create_job(
        self,
        job_type: str,
        configuration: dict[str, Any],
        priority: int = 5,
        max_retries: int = 3,
    ) -> Job:

        # Validate job configuration.
        if not job_type.strip() or len(job_type) > 100:
            raise ValueError("Invalid job type")

        if not 0 <= priority <= 9:
            raise ValueError("Priority must be between 0 and 9")

        if not 0 <= max_retries <= 10:
            raise ValueError("Max retries must be between 0 and 10")

        return self.create(
            job_type=job_type,
            configuration=configuration,
            priority=priority,
            max_retries=max_retries,
            status=JobStatus.PENDING.value,
        )

    def get_job(self, job_id: UUID) -> Job | None:

        return self.get_by_id(job_id)

    def get_job_by_task_id(
        self,
        task_id: str,
    ) -> Job | None:

        statement = select(Job).where(
            Job.task_id == task_id
        )

        return self.session.scalar(statement)

    def list_jobs(
        self,
        status: JobStatus | None = None,
        job_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[Job]:

        if offset < 0:
            raise ValueError("Offset cannot be negative")

        if not 1 <= limit <= 1000:
            raise ValueError("Invalid limit")

        statement = visible_to_principal(select(Job), Job)

        # Apply optional search filters.
        if status is not None:
            statement = statement.where(
                Job.status == status.value
            )

        if job_type is not None:
            statement = statement.where(
                Job.job_type == job_type
            )

        statement = (
            statement
            .order_by(
                Job.created_at.desc(),
                Job.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(self.session.scalars(statement).all())

    def _lock_job(self, job_id: UUID) -> Job:

        # Lock the record until the transaction finishes.
        statement = (
            select(Job)
            .where(Job.id == job_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        job = self.session.scalar(statement)

        if job is None:
            raise LookupError("Job not found")

        return job

    def _transition(
        self,
        job: Job,
        new_status: JobStatus,
    ) -> None:

        current_status = JobStatus(job.status)

        if new_status not in ALLOWED_JOB_TRANSITIONS[
            current_status
        ]:
            raise ValueError(
                f"Invalid transition: "
                f"{current_status} -> {new_status}"
            )

        now = datetime.now(timezone.utc)

        job.status = new_status.value
        job.updated_at = now

        if new_status == JobStatus.QUEUED:
            job.queued_at = now

        if new_status in TERMINAL_JOB_STATUSES:
            job.finished_at = now

        self.session.flush()

    def mark_queued(self, job_id: UUID) -> Job:

        job = self._lock_job(job_id)

        self._transition(job, JobStatus.QUEUED)

        return job

    def claim_job(
        self, job_id: UUID, *, job_type: str | None = None, task_id: str | None = None,
    ) -> Job | None:
        try:
            job = self._lock_job(job_id)
        except LookupError:
            return None
        if job_type is not None and job.job_type != job_type:
            return None
        if task_id is not None and job.task_id != task_id:
            return None

        # Prevent simultaneous workers from claiming the job.
        if job.status not in {
            JobStatus.QUEUED.value,
            JobStatus.RETRYING.value,
        }:
            return None

        if job.cancellation_requested:
            self._transition(job, JobStatus.CANCELLED)
            return None

        if job.attempt_count >= job.max_retries + 1:
            job.error_message = "Execution attempts exhausted"
            self._transition(job, JobStatus.FAILED)
            return None

        now = datetime.now(timezone.utc)

        job.attempt_count += 1
        job.started_at = job.started_at or now
        job.heartbeat_at = now
        job.progress = 0
        job.error_message = None

        self._transition(job, JobStatus.RUNNING)

        return job

    def update_progress(
        self,
        job_id: UUID,
        progress: int,
        attempt: int,
    ) -> Job:

        if type(progress) is not int or not 0 <= progress < 100:
            raise ValueError("Invalid progress")

        job = self.lock_running_attempt(job_id, attempt)

        if progress < job.progress:
            raise ValueError("Progress cannot decrease")

        now = datetime.now(timezone.utc)
        if (
            progress != job.progress
            or job.heartbeat_at is None
            or now - job.heartbeat_at >= timedelta(seconds=1)
        ):
            job.progress = progress
            job.heartbeat_at = job.updated_at = now
            self.session.flush()

        return job

    def lock_running_attempt(
        self,
        job_id: UUID,
        attempt: int,
    ) -> Job:
        if type(attempt) is not int or attempt < 1:
            raise InactiveJobAttemptError("Invalid execution attempt")
        try:
            job = self._lock_job(job_id)
        except LookupError:
            raise InactiveJobAttemptError("Job no longer exists") from None

        if job.status != JobStatus.RUNNING.value or job.attempt_count != attempt:
            raise InactiveJobAttemptError("Execution attempt is no longer active")
        return job

    def update_heartbeat(
        self,
        job_id: UUID,
        attempt: int,
    ) -> Job:

        job = self.lock_running_attempt(job_id, attempt)
        job.heartbeat_at = job.updated_at = datetime.now(timezone.utc)

        self.session.flush()

        return job

    def complete_job(
        self,
        job_id: UUID,
        result: dict[str, Any],
        attempt: int,
    ) -> Job:

        job = self.lock_running_attempt(job_id, attempt)

        if job.cancellation_requested:
            self._transition(job, JobStatus.CANCELLED)
            return job

        job.result = result
        job.progress = 100
        job.error_message = None

        self._transition(job, JobStatus.COMPLETED)

        return job

    def fail_job(
        self,
        job_id: UUID,
        attempt: int,
    ) -> Job:

        job = self.lock_running_attempt(job_id, attempt)
        if job.cancellation_requested:
            self._transition(job, JobStatus.CANCELLED)
            return job

        # Avoid storing sensitive exception details.
        job.error_message = "Background execution failed"

        self._transition(job, JobStatus.FAILED)

        return job

    def schedule_retry(
        self,
        job_id: UUID,
        attempt: int,
    ) -> Job:

        job = self.lock_running_attempt(job_id, attempt)
        if job.experiment_id is not None or job.agent_run_id is not None:
            raise ValueError("An attempt with persistent outputs cannot be retried")

        if job.cancellation_requested:
            self._transition(job, JobStatus.CANCELLED)

        elif job.attempt_count >= job.max_retries + 1:
            job.error_message = "Retry limit reached"
            self._transition(job, JobStatus.FAILED)

        else:
            job.task_id = str(uuid4())
            job.dispatch_count = 0
            job.dispatch_after = datetime.now(timezone.utc) + timedelta(
                seconds=min(300, 2 ** job.attempt_count),
            )
            self._transition(job, JobStatus.RETRYING)

        return job

    def request_cancellation(
        self,
        job_id: UUID,
        *, check_owner: bool = False,
    ) -> Job:

        job = self._lock_job(job_id)
        if check_owner and not can_read(job):
            raise LookupError("Job not found")

        if JobStatus(job.status) in TERMINAL_JOB_STATUSES:
            return job

        if not job.cancellation_requested:
            job.cancellation_requested = True
            job.updated_at = datetime.now(timezone.utc)

        # Jobs that have not started can be cancelled immediately.
        if job.status in {
            JobStatus.PENDING.value,
            JobStatus.QUEUED.value,
            JobStatus.RETRYING.value,
        }:
            self._transition(job, JobStatus.CANCELLED)

        self.session.flush()

        return job

    def acknowledge_cancellation(
        self,
        job_id: UUID,
        attempt: int,
    ) -> Job:

        job = self.lock_running_attempt(job_id, attempt)

        if not job.cancellation_requested:
            raise ValueError("Cancellation was not requested")

        self._transition(job, JobStatus.CANCELLED)

        return job
