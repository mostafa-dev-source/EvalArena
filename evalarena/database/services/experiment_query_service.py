# Queries experiments and preserves the existing JSON-shaped API contract.

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload, selectinload

from evalarena.agents.security import redact
from evalarena.api.security_context import visible_to_principal
from evalarena.database.models import DatasetVersion, Experiment, ModelVersion


class ExperimentQueryService:
    def __init__(self, session: Session):
        self.session = session

    def serialize(self, experiment: Experiment) -> dict:
        configuration = experiment.configuration
        metadata = {
            "status": experiment.status,
            "experiment_type": experiment.experiment_type,
            "evaluation_protocol": experiment.evaluation_protocol,
            "model_version_id": str(experiment.model_version_id),
            "dataset_version_id": str(experiment.dataset_version_id) if experiment.dataset_version_id else None,
        }
        if configuration.get("source") == "legacy_json":
            return {**redact(configuration["original_record"]), **metadata}

        accuracy = next((metric.value for metric in experiment.metrics
                         if metric.name == "accuracy" and metric.split == "test"), None)
        training_time = (sum(run.training_seconds for run in experiment.training_runs)
                         if experiment.training_runs else None)
        return {
            "experiment_id": experiment.id.hex, "model": experiment.model_version.model.name,
            "dataset": experiment.dataset_version.dataset.name if experiment.dataset_version else None,
            "accuracy": accuracy, "parameters": redact(configuration.get("parameters", {})),
            "training_time": training_time, "inference_time": configuration.get("inference_time_seconds"),
            "timestamp": experiment.created_at.isoformat(), **metadata,
        }

    def list_experiments(self, offset: int = 0, limit: int = 100, *,
                         status: str | None = None, experiment_type: str | None = None,
                         model_version_id: UUID | None = None, dataset_version_id: UUID | None = None,
                         evaluation_protocol: str | None = None) -> dict:
        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination")
        filters = [column == value for column, value in (
            (Experiment.status, status), (Experiment.experiment_type, experiment_type),
            (Experiment.model_version_id, model_version_id), (Experiment.dataset_version_id, dataset_version_id),
            (Experiment.evaluation_protocol, evaluation_protocol),
        ) if value is not None]
        statement = (
            visible_to_principal(select(Experiment), Experiment).where(*filters)
            .options(
                # Join scalar relationships without multiplying rows in a paginated result.
                joinedload(Experiment.model_version).joinedload(ModelVersion.model),
                joinedload(Experiment.dataset_version).joinedload(DatasetVersion.dataset),
                selectinload(Experiment.metrics), selectinload(Experiment.training_runs),
            )
            .order_by(Experiment.created_at.desc(), Experiment.id.desc()).offset(offset).limit(limit)
        )
        total = self.session.scalar(visible_to_principal(
            select(func.count()).select_from(Experiment), Experiment,
        ).where(*filters))
        return {"total": total, "experiments": [self.serialize(record) for record in self.session.scalars(statement)]}
