# Persists experiments and their measured outcomes in short database transactions.

from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from sqlalchemy.orm import Session

from evalarena.agents.security import redact
from evalarena.api.security_context import can_read, owner_id
from evalarena.database.connection import session_scope
from evalarena.database.models import Dataset, DatasetVersion, Model, ModelVersion
from evalarena.database.repositories import (
    BenchmarkRepository, EvaluationMetricRepository, ExperimentRepository, TrainingRunRepository,
)
from evalarena.database.repositories.catalog_registration import register_catalog_record

TransactionFactory = Callable[[], AbstractContextManager[Session]]
Result = TypeVar("Result")


class Measurement(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ExperimentSpecification(Measurement):
    model_name: str = Field(min_length=1, max_length=150)
    model_version: str = Field(min_length=1, max_length=50)
    framework: str = Field(min_length=1, max_length=50)
    experiment_type: str = Field(min_length=1, max_length=50)
    evaluation_protocol: str | None = Field(default=None, min_length=1, max_length=120)
    dataset_name: str | None = Field(default=None, min_length=1, max_length=150)
    dataset_version: str | None = Field(default=None, min_length=1, max_length=50)
    dataset_checksum: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class MetricMeasurement(Measurement):
    name: str = Field(min_length=1, max_length=100)
    value: float
    split: str = Field(min_length=1, max_length=30)
    unit: str | None = Field(default=None, max_length=30)


class TrainingMeasurement(Measurement):
    training_seconds: float = Field(ge=0)
    epochs_trained: int | None = Field(default=None, ge=0)
    best_validation_loss: float | None = Field(default=None, ge=0)
    stopped_early: bool | None = None
    hyperparameters: dict[str, JsonValue] = Field(default_factory=dict)
    history: dict[str, JsonValue] = Field(default_factory=dict)


class BenchmarkMeasurement(Measurement):
    benchmark_type: str = Field(min_length=1, max_length=50)
    sample_count: int = Field(gt=0)
    average_latency_ms: float = Field(ge=0)
    p95_latency_ms: float | None = Field(default=None, ge=0)
    throughput: float | None = Field(default=None, ge=0)
    throughput_unit: str | None = Field(default=None, max_length=30)
    memory_mb: float | None = Field(default=None, ge=0)
    device: str | None = Field(default=None, max_length=100)
    details: dict[str, JsonValue] = Field(default_factory=dict)


class ExperimentMeasurements(Measurement):
    metrics: list[MetricMeasurement] = Field(default_factory=list)
    benchmarks: list[BenchmarkMeasurement] = Field(default_factory=list)
    training: TrainingMeasurement | None = None
    parameter_count: int | None = Field(default=None, ge=0)
    artifact_path: str | None = None
    details: dict[str, JsonValue] = Field(default_factory=dict)


class ExperimentPersistenceService:
    def __init__(self, transaction: TransactionFactory = session_scope):
        self.transaction = transaction

    def start(self, specification: ExperimentSpecification) -> UUID:
        if specification.evaluation_protocol and not (
            specification.dataset_name and specification.dataset_version and specification.dataset_checksum
        ):
            raise ValueError("A verified evaluation protocol requires a versioned dataset with a checksum")
        parameters = redact(specification.parameters)
        with self.transaction() as session:
            model = register_catalog_record(
                session, Model, ("name",), name=specification.model_name,
                framework=specification.framework, model_type=specification.experiment_type,
            )
            model_version = register_catalog_record(
                session, ModelVersion, ("model_id", "version"), model_id=model.id,
                version=specification.model_version,
                configuration={"version_verified": True, "parameters": parameters},
            )
            if model_version.configuration != {"version_verified": True, "parameters": parameters}:
                raise ValueError("Model version was already registered with different parameters")
            dataset_version = None
            if specification.dataset_name and specification.dataset_version:
                dataset = register_catalog_record(
                    session, Dataset, ("name",), name=specification.dataset_name,
                    task_type=specification.experiment_type,
                )
                if not can_read(dataset, shared=True):
                    raise ValueError("Dataset is unavailable")
                dataset_version = register_catalog_record(
                    session, DatasetVersion, ("dataset_id", "version"), dataset_id=dataset.id,
                    version=specification.dataset_version, checksum=specification.dataset_checksum,
                    configuration={"version_verified": bool(specification.dataset_checksum)},
                )
                if dataset_version.checksum != specification.dataset_checksum:
                    raise ValueError("Dataset version was already registered with a different checksum")
            repository = ExperimentRepository(session)
            experiment = repository.create(
                name=specification.model_name,
                owner_id=owner_id(),
                model_version_id=model_version.id,
                dataset_version_id=dataset_version.id if dataset_version else None,
                experiment_type=specification.experiment_type,
                evaluation_protocol=specification.evaluation_protocol,
                configuration={"parameters": parameters},
                created_at=datetime.now(timezone.utc),
            )
            repository.update_status(experiment.id, "running")
            return experiment.id

    def complete(self, experiment_id: UUID, measurements: ExperimentMeasurements) -> None:
        with self.transaction() as session:
            experiment = ExperimentRepository(session).update_status(experiment_id, "completed")
            if measurements.training is not None:
                TrainingRunRepository(session).create(
                    experiment_id=experiment_id, **redact(measurements.training.model_dump()),
                )
            metric_repository = EvaluationMetricRepository(session)
            for metric in measurements.metrics:
                metric_repository.add_metric(experiment_id=experiment_id, **metric.model_dump())
            benchmark_repository = BenchmarkRepository(session)
            for benchmark in measurements.benchmarks:
                benchmark_repository.create(experiment_id=experiment_id, **redact(benchmark.model_dump()))
            experiment.configuration = {**experiment.configuration, "measurements": redact(measurements.details)}
            if measurements.parameter_count is not None or measurements.artifact_path is not None:
                model_version = experiment.model_version
                if measurements.parameter_count is not None:
                    model_version.parameter_count = measurements.parameter_count
                if measurements.artifact_path is not None:
                    model_version.artifact_path = measurements.artifact_path

    def fail(self, experiment_id: UUID) -> None:
        with self.transaction() as session:
            ExperimentRepository(session).update_status(experiment_id, "failed")

    def cancel(self, experiment_id: UUID) -> None:
        with self.transaction() as session:
            ExperimentRepository(session).update_status(experiment_id, "cancelled")

    def execute(
        self, specification: ExperimentSpecification,
        operation: Callable[[], tuple[Result, ExperimentMeasurements]],
    ) -> tuple[UUID, Result]:
        return self.execute_with_id(specification, lambda _: operation())

    def execute_with_id(
        self, specification: ExperimentSpecification,
        operation: Callable[[UUID], tuple[Result, ExperimentMeasurements]],
    ) -> tuple[UUID, Result]:
        experiment_id = self.start(specification)
        try:
            result, measurements = operation(experiment_id)
            self.complete(experiment_id, measurements)
        except Exception:
            # A failed completion rolls back its metrics, training result, and status.
            self.fail(experiment_id)
            raise
        return experiment_id, result
