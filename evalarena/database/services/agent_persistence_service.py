# Stores observed agent attempts, security decisions, and terminal reviews.

from collections.abc import Callable
from threading import Lock
from time import perf_counter
from uuid import UUID

from evalarena.agents.planning import Plan
from evalarena.agents.team import TeamResult, ToolAttempt
from evalarena.api.security_context import owner_id
from evalarena.database.connection import session_scope
from evalarena.database.repositories import AgentRunRepository, ToolExecutionRepository
from evalarena.database.services.experiment_service import TransactionFactory

_NUMERIC_OUTPUTS = frozenset({
    "training_accuracy", "testing_accuracy", "training_seconds", "inference_latency_ms",
    "inference_batch_size", "inference_runs", "average_inference_latency_ms",
    "p95_inference_latency_ms", "inference_rows_per_second", "accuracy_gap", "overfitting",
    "argument_validation_passed",
})


def measured_output(result) -> dict | None:
    if not isinstance(result, dict):
        return None
    return {key: value for key, value in result.items()
            if key in _NUMERIC_OUTPUTS and type(value) in (int, float, bool)}


class AgentPersistenceService:
    def __init__(self, transaction: TransactionFactory = session_scope):
        self.transaction = transaction

    def start(self, engine: str, dataset: str, plan: Plan) -> UUID:
        with self.transaction() as database_session:
            repository = AgentRunRepository(database_session)
            record = repository.create(
                agent_name="EvalArena engineering team", engine=engine,
                owner_id=owner_id(),
                objective=f"Run the registered evaluation plan for {dataset}",
                configuration={"dataset": dataset},
                plan={"tasks": [task.model_dump(mode="json", exclude={"arguments"}) for task in plan.tasks]},
            )
            run_id = record.id
            repository.update_status(run_id, "running")
            return run_id

    def run(self, engine: str, dataset: str, plan: Plan,
            execute: Callable[[Callable[[ToolAttempt], None]], TeamResult]) -> tuple[UUID, TeamResult]:
        run_id = self.start(engine, dataset, plan)
        attempts: list[ToolAttempt] = []
        observer_lock = Lock()

        def observe(attempt: ToolAttempt) -> None:
            with observer_lock:
                attempts.append(attempt)

        started = perf_counter()
        try:
            result = execute(observe)
        except Exception:
            self.finish(run_id, attempts, (perf_counter() - started) * 1000, "failed")
            raise
        duration_ms = (perf_counter() - started) * 1000
        execution_status = result.execution.status
        terminal = execution_status if execution_status in ("completed", "cancelled") else "failed"
        self.finish(run_id, attempts, duration_ms, terminal, result)
        return run_id, result

    def finish(self, run_id: UUID, attempts: list[ToolAttempt], duration_ms: float,
               status: str, result: TeamResult | None = None) -> None:
        with self.transaction() as database_session:
            tools = ToolExecutionRepository(database_session)
            for attempt in sorted(attempts, key=lambda event: event.sequence_number):
                tools.record_execution(
                    agent_run_id=run_id, agent_role=attempt.role, tool_name=attempt.tool,
                    status=attempt.status, duration_ms=attempt.duration_ms,
                    call_id=attempt.call_id, attempt=attempt.attempt, sequence_number=attempt.sequence_number,
                    arguments=measured_output(attempt.arguments), result=measured_output(attempt.result),
                    error_type=attempt.error_type,
                    security_details={"category": attempt.security_category} if attempt.security_category else {},
                )
            report = None
            if result is not None:
                report = {
                    "execution_status": result.execution.status,
                    "review": result.review.model_dump(mode="json"),
                    "replans": result.execution.replans,
                    "task_outcomes": {task_id: step.status for task_id, step in result.execution.results.items()},
                }
            AgentRunRepository(database_session).update_status(
                run_id, status, duration_ms=duration_ms, report=report,
                accepted=result.review.accepted if result else None,
            )
