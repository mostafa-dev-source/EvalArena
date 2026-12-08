# Exposes validated PostgreSQL catalogs, experiment results, leaderboards and run history.

from datetime import datetime
from typing import Annotated, Generic, Literal, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, JsonValue
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalarena.agents.team import TeamResult
from evalarena.api.dependencies import get_agent_service, get_db
from evalarena.api.schemas.agents import AgentRunRequest
from evalarena.api.services.agent_service import AgentService
from evalarena.database.models import AgentRun, Benchmark, DatasetVersion, EvaluationMetric, ModelVersion, ToolExecution, TrainingRun
from evalarena.database.repositories import AgentRunRepository, DatasetRepository, ExperimentRepository, ModelRepository, ToolExecutionRepository
from evalarena.database.services.experiment_query_service import ExperimentQueryService

router = APIRouter(prefix="/api/v1", tags=["Persistence"])
DatabaseSession = Annotated[Session, Depends(get_db)]
Offset = Annotated[int, Query(ge=0)]
Limit = Annotated[int, Query(ge=1, le=100)]
RunStatus = Literal["pending", "running", "completed", "failed", "cancelled"]
Record = TypeVar("Record")


class Page(BaseModel, Generic[Record]):
    total: int
    items: list[Record]


class StoredRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    created_at: datetime


class CatalogModel(StoredRecord):
    name: str
    framework: str
    model_type: str


class CatalogDataset(StoredRecord):
    name: str
    task_type: str


class CatalogVersion(StoredRecord):
    version: str


class StoredTrainingRun(StoredRecord):
    epochs_trained: int | None
    training_seconds: float
    best_validation_loss: float | None
    stopped_early: bool | None
    history: dict[str, JsonValue]
    hyperparameters: dict[str, JsonValue]


class StoredMetric(StoredRecord):
    name: str
    value: float
    split: str
    unit: str | None


class StoredBenchmark(StoredRecord):
    benchmark_type: str
    sample_count: int
    average_latency_ms: float
    p95_latency_ms: float | None
    throughput: float | None
    throughput_unit: str | None
    memory_mb: float | None
    device: str | None
    details: dict[str, JsonValue]


class LeaderboardEntry(BaseModel):
    rank: int
    experiment_id: UUID
    model_name: str
    model_version: str
    dataset_name: str
    dataset_version: str
    score: float
    metric: str
    split: str
    evaluation_protocol: str


class StoredAgentRun(StoredRecord):
    agent_name: str
    engine: str
    objective: str
    status: RunStatus
    duration_ms: float | None
    accepted: bool | None


class StoredAgentDetails(StoredAgentRun):
    plan: dict[str, JsonValue]
    report: dict[str, JsonValue]
    started_at: datetime | None
    finished_at: datetime | None


class StoredToolAttempt(StoredRecord):
    call_id: UUID
    sequence_number: int | None
    agent_role: str
    tool_name: str
    status: str
    attempt: int
    duration_ms: float
    error_type: str | None
    security_details: dict[str, JsonValue]


class PersistedAgentResult(BaseModel):
    run_id: UUID
    result: TeamResult


def require_record(record):
    if record is None:
        raise HTTPException(status_code=404, detail="Record not found")
    return record


def page_records(session: Session, record_type, predicate, offset: int, limit: int) -> dict:
    query = select(record_type).where(predicate)
    records = session.scalars(query.order_by(record_type.created_at, record_type.id).offset(offset).limit(limit))
    total = session.scalar(select(func.count()).select_from(record_type).where(predicate))
    return {"items": list(records), "total": total}


@router.get("/models/catalog", response_model=Page[CatalogModel])
def list_registered_models(session: DatabaseSession, offset: Offset = 0, limit: Limit = 50):
    records = ModelRepository(session)
    return {"items": records.get_all(offset, limit), "total": records.count()}


@router.get("/models/{model_id}/versions", response_model=Page[CatalogVersion])
def list_model_versions(model_id: UUID, session: DatabaseSession, offset: Offset = 0, limit: Limit = 50):
    require_record(ModelRepository(session).get_by_id(model_id))
    return page_records(session, ModelVersion, ModelVersion.model_id == model_id, offset, limit)


@router.get("/datasets", response_model=Page[CatalogDataset])
def list_datasets(session: DatabaseSession, offset: Offset = 0, limit: Limit = 50):
    records = DatasetRepository(session)
    return {"items": records.get_all(offset, limit), "total": records.count()}


@router.get("/datasets/{dataset_id}/versions", response_model=Page[CatalogVersion])
def list_dataset_versions(dataset_id: UUID, session: DatabaseSession, offset: Offset = 0, limit: Limit = 50):
    require_record(DatasetRepository(session).get_by_id(dataset_id))
    return page_records(session, DatasetVersion, DatasetVersion.dataset_id == dataset_id, offset, limit)


@router.get("/experiments/{experiment_id}", response_model=dict[str, JsonValue])
def get_experiment(experiment_id: UUID, session: DatabaseSession):
    experiment = require_record(ExperimentRepository(session).get_details(experiment_id))
    return ExperimentQueryService(session).serialize(experiment)


@router.get("/experiments/{experiment_id}/training-runs", response_model=Page[StoredTrainingRun])
def get_training_runs(experiment_id: UUID, session: DatabaseSession, offset: Offset = 0, limit: Limit = 50):
    require_record(ExperimentRepository(session).get_by_id(experiment_id))
    return page_records(session, TrainingRun, TrainingRun.experiment_id == experiment_id, offset, limit)


@router.get("/experiments/{experiment_id}/metrics", response_model=Page[StoredMetric])
def get_evaluation_metrics(experiment_id: UUID, session: DatabaseSession, offset: Offset = 0, limit: Limit = 50):
    require_record(ExperimentRepository(session).get_by_id(experiment_id))
    return page_records(session, EvaluationMetric, EvaluationMetric.experiment_id == experiment_id, offset, limit)


@router.get("/experiments/{experiment_id}/benchmarks", response_model=Page[StoredBenchmark])
def get_benchmarks(experiment_id: UUID, session: DatabaseSession, offset: Offset = 0, limit: Limit = 50):
    require_record(ExperimentRepository(session).get_by_id(experiment_id))
    return page_records(session, Benchmark, Benchmark.experiment_id == experiment_id, offset, limit)


@router.get("/leaderboards", response_model=list[LeaderboardEntry])
def get_leaderboard(
    session: DatabaseSession, dataset_version_id: UUID,
    evaluation_protocol: Annotated[str, Query(min_length=1, max_length=120)],
    metric: Literal["accuracy", "precision", "recall", "f1_score", "faithfulness", "perplexity",
                    "loss", "latency_ms", "throughput"] = "accuracy",
    split: Literal["train", "validation", "test", "benchmark", "validation_before", "validation_after"] = "test",
    experiment_type: Annotated[str, Query(min_length=1, max_length=50)] = "classification",
    model_version_id: UUID | None = None, order: Literal["asc", "desc"] | None = None,
    offset: Offset = 0, limit: Limit = 20,
    ranking: Literal["experiments", "models"] = "experiments",
):
    require_record(session.get(DatasetVersion, dataset_version_id))
    higher_is_better = order == "desc" if order else metric not in {"loss", "perplexity", "latency_ms"}
    return ExperimentRepository(session).get_leaderboard(
        dataset_version_id, metric, split, experiment_type, higher_is_better, limit,
        evaluation_protocol=evaluation_protocol, model_version_id=model_version_id, offset=offset,
        unique_models=ranking == "models",
    )


@router.post("/agent-runs", response_model=PersistedAgentResult, status_code=201)
def run_persistent_agents(request: AgentRunRequest, service: AgentService = Depends(get_agent_service)):
    run_id, result = service.run_persistent(request)
    return {"run_id": run_id, "result": result}


@router.get("/agent-runs", response_model=Page[StoredAgentRun])
def list_agent_runs(session: DatabaseSession, status: RunStatus | None = None,
                    offset: Offset = 0, limit: Limit = 50):
    statement = select(func.count()).select_from(AgentRun)
    if status is not None:
        statement = statement.where(AgentRun.status == status)
    return {"items": AgentRunRepository(session).filter_runs(status=status, offset=offset, limit=limit),
            "total": session.scalar(statement)}


@router.get("/agent-runs/statistics")
def get_agent_statistics(session: DatabaseSession) -> dict:
    return AgentRunRepository(session).get_statistics()


@router.get("/agent-runs/{run_id}", response_model=StoredAgentDetails)
def get_agent_run(run_id: UUID, session: DatabaseSession):
    return require_record(AgentRunRepository(session).get_by_id(run_id))


@router.get("/agent-runs/{run_id}/tool-executions", response_model=Page[StoredToolAttempt])
def get_agent_tool_attempts(run_id: UUID, session: DatabaseSession, offset: Offset = 0, limit: Limit = 50):
    require_record(AgentRunRepository(session).get_by_id(run_id))
    repository = ToolExecutionRepository(session)
    total = session.scalar(select(func.count()).select_from(ToolExecution).where(ToolExecution.agent_run_id == run_id))
    return {"items": repository.get_by_run(run_id, offset, limit), "total": total}


@router.get("/tool-executions/statistics")
def get_tool_reliability(session: DatabaseSession, run_id: UUID | None = None) -> list[dict]:
    if run_id is not None:
        require_record(AgentRunRepository(session).get_by_id(run_id))
    return ToolExecutionRepository(session).get_tool_statistics(run_id)
