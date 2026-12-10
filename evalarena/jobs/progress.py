# Reports background training progress to PostgreSQL.

from uuid import UUID

from evalarena.database.connection import session_scope
from evalarena.database.repositories.job_repository import (
    JobRepository,
)


class JobCancellationError(RuntimeError):
    """Indicates that cancellation was requested."""


class TrainingProgressReporter:
    def __init__(self, job_id: UUID, attempt: int) -> None:
        self.job_id = job_id
        self.attempt = attempt
        self._total_epochs: int | None = None
        self._completed_epochs = 0

    def check_cancellation(self) -> None:
        with session_scope() as session:
            job = JobRepository(session).update_heartbeat(self.job_id, self.attempt)
        if job.cancellation_requested:
            raise JobCancellationError("Training cancellation requested")

    def report(self, completed_epochs: int, total_epochs: int) -> None:
        if type(total_epochs) is not int or total_epochs <= 0:
            raise ValueError("Invalid total epochs")
        if self._total_epochs is not None and total_epochs != self._total_epochs:
            raise ValueError("Total epochs cannot change during an attempt")
        if type(completed_epochs) is not int or not 0 <= completed_epochs <= total_epochs:
            raise ValueError("Invalid completed epochs")
        if completed_epochs < self._completed_epochs:
            raise ValueError("Completed epochs cannot decrease")

        # Reserve 100% for successful completion.
        progress = min(99, completed_epochs * 100 // total_epochs)

        # Persist actual progress and update the heartbeat.
        with session_scope() as session:
            repository = JobRepository(session)

            job = repository.update_progress(
                job_id=self.job_id,
                progress=progress,
                attempt=self.attempt,
            )

        self._total_epochs = total_epochs
        self._completed_epochs = completed_epochs

        if job.cancellation_requested:
            raise JobCancellationError("Training cancellation requested")
