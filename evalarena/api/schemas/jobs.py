# Defines typed background job submissions and public lifecycle results.

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from evalarena.api.schemas.agents import AgentRunRequest
from evalarena.api.schemas.llm import FineTuningRequest
from evalarena.api.schemas.rag import RAGEvaluationRequest
from evalarena.api.schemas.training import ClassicalTrainingRequest, NeuralTrainingRequest
from evalarena.jobs.job_status import JobStatus

JobType = Literal["worker_health", "neural_training", "classical_training", "llm_fine_tuning",
                  "rag_evaluation", "agent_execution"]


class EmptyConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")


CONFIGURATION_SCHEMAS: dict[str, type[BaseModel]] = {
    "worker_health": EmptyConfiguration,
    "neural_training": NeuralTrainingRequest,
    "classical_training": ClassicalTrainingRequest,
    "llm_fine_tuning": FineTuningRequest,
    "rag_evaluation": RAGEvaluationRequest,
    "agent_execution": AgentRunRequest,
}


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    job_type: JobType
    configuration: dict[str, JsonValue] = Field(default_factory=dict, max_length=25)
    priority: int = Field(default=5, ge=0, le=9)
    max_retries: int = Field(default=3, ge=0, le=10)

    def validated_configuration(self) -> dict:
        return CONFIGURATION_SCHEMAS[self.job_type].model_validate(self.configuration).model_dump(mode="json")


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    job_type: str
    status: JobStatus
    priority: int
    progress: int
    attempt_count: int
    max_retries: int
    experiment_id: UUID | None
    agent_run_id: UUID | None
    error_message: str | None
    cancellation_requested: bool
    created_at: datetime
    queued_at: datetime | None
    started_at: datetime | None
    heartbeat_at: datetime | None
    finished_at: datetime | None


class JobPage(BaseModel):
    items: list[JobResponse]
    offset: int
    limit: int
    has_more: bool


class JobResult(BaseModel):
    id: UUID
    status: JobStatus
    result: dict[str, JsonValue]
