# Routes background job deliveries through the existing AI workload services.

from collections.abc import Callable
from contextlib import nullcontext
from uuid import UUID

from evalarena.agents.planning import Plan
from evalarena.agents.team import TeamResult, ToolAttempt
from evalarena.api.schemas.agents import AgentRunRequest
from evalarena.api.schemas.llm import FineTuningRequest
from evalarena.api.schemas.rag import RAGEvaluationRequest
from evalarena.api.schemas.training import ClassicalTrainingRequest, NeuralTrainingRequest
from evalarena.database.connection import session_scope
from evalarena.database.models.job import Job
from evalarena.database.repositories.job_repository import JobRepository
from evalarena.database.services.agent_persistence_service import AgentPersistenceService
from evalarena.jobs.celery_app import celery_app
from evalarena.jobs.execution import JobExperimentPersistence, active_job, run_job
from evalarena.jobs.progress import TrainingProgressReporter


class JobAgentPersistence(AgentPersistenceService):
    def __init__(self, job_id: UUID, attempt: int) -> None:
        super().__init__()
        self.job_id = job_id
        self.attempt = attempt

    def start(self, engine: str, dataset: str, plan: Plan) -> UUID:
        with session_scope() as session:
            persistence = AgentPersistenceService(lambda: nullcontext(session))
            run_id = persistence.start(engine, dataset, plan)
            job = active_job(session, self.job_id, self.attempt)
            job.agent_run_id = run_id
            return run_id

    def finish(
        self,
        run_id: UUID,
        attempts: list[ToolAttempt],
        duration_ms: float,
        status: str,
        result: TeamResult | None = None,
    ) -> None:
        with session_scope() as session:
            repository = JobRepository(session)
            job = repository.lock_running_attempt(self.job_id, self.attempt)
            if job.cancellation_requested:
                status = "cancelled"
            elif status == "cancelled":
                job.cancellation_requested = True
                session.flush()
            persistence = AgentPersistenceService(lambda: nullcontext(session))
            persistence.finish(run_id, attempts, duration_ms, status, result)
            if status == "completed" and result is not None:
                repository.complete_job(
                    self.job_id,
                    {
                        "agent_run_id": run_id.hex,
                        "result": result.model_dump(mode="json"),
                    },
                    self.attempt,
                )
            else:
                repository.fail_job(self.job_id, self.attempt)


def deliver(
    job_id: str,
    job_type: str,
    task_id: str | None,
    operation: Callable[[Job, TrainingProgressReporter], None],
) -> dict[str, str]:
    try:
        identifier = UUID(job_id)
    except (AttributeError, TypeError, ValueError):
        label = "neural training" if job_type == "neural_training" else "background"
        raise ValueError(f"Invalid {label} job ID") from None
    failure = (
        "Background neural training failed"
        if job_type == "neural_training"
        else "Background execution failed"
    )
    return run_job(identifier, job_type, task_id, operation, failure_message=failure)


@celery_app.task(name="evalarena.jobs.train_neural_model", bind=True)
def train_neural_model(task, job_id: str) -> dict[str, str]:
    def train(job: Job, reporter: TrainingProgressReporter) -> None:
        from evalarena.api.services.neural_training_service import NeuralTrainingService

        request = NeuralTrainingRequest.model_validate(job.configuration)
        service = NeuralTrainingService(persistence=JobExperimentPersistence(job.id, job.attempt_count))
        service.train(request, progress_callback=reporter.report)

    return deliver(job_id, "neural_training", task.request.id, train)


@celery_app.task(name="evalarena.jobs.train_classical_model", bind=True)
def train_classical_model(task, job_id: str) -> dict[str, str]:
    def train(job: Job, _reporter: TrainingProgressReporter) -> None:
        from evalarena.api.services.classical_training_service import ClassicalTrainingService

        request = ClassicalTrainingRequest.model_validate(job.configuration)
        service = ClassicalTrainingService(JobExperimentPersistence(job.id, job.attempt_count))
        service.train(request.model_name)

    return deliver(job_id, "classical_training", task.request.id, train)


@celery_app.task(name="evalarena.jobs.fine_tune_llm", bind=True)
def fine_tune_llm(task, job_id: str) -> dict[str, str]:
    def train(job: Job, reporter: TrainingProgressReporter) -> None:
        from evalarena.api.services.fine_tuning_service import FineTuningService

        request = FineTuningRequest.model_validate(job.configuration)
        service = FineTuningService(persistence=JobExperimentPersistence(job.id, job.attempt_count))
        service.fine_tune(request, progress_callback=reporter.report)

    return deliver(job_id, "llm_fine_tuning", task.request.id, train)


@celery_app.task(name="evalarena.jobs.evaluate_rag", bind=True)
def evaluate_rag(task, job_id: str) -> dict[str, str]:
    def evaluate(job: Job, _reporter: TrainingProgressReporter) -> None:
        from evalarena.api.services.rag_evaluation_service import RAGEvaluationService

        request = RAGEvaluationRequest.model_validate(job.configuration).model_copy(
            update={"persist": True}
        )
        service = RAGEvaluationService(
            persistence=JobExperimentPersistence(job.id, job.attempt_count),
            background=True,
            progress=_reporter.report,
        )
        service.evaluate(request)

    return deliver(job_id, "rag_evaluation", task.request.id, evaluate)


@celery_app.task(name="evalarena.jobs.execute_agents", bind=True)
def execute_agents(task, job_id: str) -> dict[str, str]:
    def execute(job: Job, _reporter: TrainingProgressReporter) -> None:
        from evalarena.api.services.agent_service import AgentService

        request = AgentRunRequest.model_validate(job.configuration)
        AgentService(persistence=JobAgentPersistence(job.id, job.attempt_count)).run_persistent(request)

    return deliver(job_id, "agent_execution", task.request.id, execute)
