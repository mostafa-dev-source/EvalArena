# Manages AI experiments, lifecycle transitions and database leaderboards.

from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from evalarena.database.models import (
    Experiment,
    Model,
    ModelVersion,
    Dataset,
    DatasetVersion,
    EvaluationMetric,
)

from evalarena.database.repositories.base_repository import (
    BaseRepository,
)


class ExperimentRepository(BaseRepository[Experiment]):

    ALLOWED_TRANSITIONS = {
        "pending": {"running", "cancelled"},
        "running": {"completed", "failed", "cancelled"},
        "completed": set(),
        "failed": set(),
        "cancelled": set(),
    }

    def __init__(self, session: Session):

        super().__init__(session, Experiment)

    def get_details(
        self,
        experiment_id: UUID,
    ) -> Experiment | None:

        # Load related results without repeated database queries.
        statement = (
            select(Experiment)
            .where(Experiment.id == experiment_id)
            .options(
                selectinload(Experiment.model_version)
                .selectinload(ModelVersion.model),

                selectinload(Experiment.dataset_version)
                .selectinload(DatasetVersion.dataset),

                selectinload(Experiment.training_runs),
                selectinload(Experiment.metrics),
                selectinload(Experiment.benchmarks),
            )
        )

        return self.session.scalars(
            statement
        ).one_or_none()

    def filter_experiments(
        self,
        status: str | None = None,
        experiment_type: str | None = None,
        model_version_id: UUID | None = None,
        dataset_version_id: UUID | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[Experiment]:

        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination")

        statement = select(Experiment)

        # Apply only the filters requested by the caller.
        if status is not None:

            if status not in self.ALLOWED_TRANSITIONS:
                raise ValueError("Invalid experiment status")

            statement = statement.where(
                Experiment.status == status
            )

        if experiment_type is not None:

            statement = statement.where(
                Experiment.experiment_type == experiment_type
            )

        if model_version_id is not None:

            statement = statement.where(
                Experiment.model_version_id == model_version_id
            )

        if dataset_version_id is not None:

            statement = statement.where(
                Experiment.dataset_version_id == dataset_version_id
            )

        statement = (
            statement
            .order_by(
                Experiment.created_at.desc(),
                Experiment.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(
            self.session.scalars(statement).all()
        )

    def update_status(
        self,
        experiment_id: UUID,
        new_status: str,
        error_message: str | None = None,
    ) -> Experiment:

        # Lock the record to prevent conflicting status updates.
        statement = (
            select(Experiment)
            .where(Experiment.id == experiment_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        experiment = self.session.scalars(
            statement
        ).one_or_none()

        if experiment is None:
            raise LookupError("Experiment not found")

        allowed = self.ALLOWED_TRANSITIONS[
            experiment.status
        ]

        if new_status not in allowed:

            raise ValueError(
                f"Invalid transition: "
                f"{experiment.status} -> {new_status}"
            )

        now = datetime.now(timezone.utc)

        if new_status == "running":
            experiment.started_at = now

        if new_status in {
            "completed",
            "failed",
            "cancelled",
        }:

            # Pending experiments may be cancelled before starting.
            if experiment.started_at is None:
                experiment.started_at = now

            experiment.finished_at = now

        if new_status == "failed":

            experiment.error_message = (
                error_message or "Experiment failed"
            )

        experiment.status = new_status

        self.session.flush()

        return experiment

    def get_leaderboard(
        self,
        dataset_version_id: UUID,
        metric_name: str = "accuracy",
        split: str = "test",
        experiment_type: str = "classification",
        higher_is_better: bool = True,
        limit: int = 10,
    ) -> list[dict]:

        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100")

        # Accuracy should be ranked descending,
        # while loss and perplexity should be ascending.
        ordering = (
            EvaluationMetric.value.desc()
            if higher_is_better
            else EvaluationMetric.value.asc()
        )

        statement = (
            select(
                Experiment.id.label("experiment_id"),
                Model.name.label("model_name"),
                ModelVersion.version.label("model_version"),
                Dataset.name.label("dataset_name"),
                DatasetVersion.version.label("dataset_version"),
                EvaluationMetric.value.label("score"),
            )
            .select_from(Experiment)
            .join(
                ModelVersion,
                Experiment.model_version_id == ModelVersion.id,
            )
            .join(Model, ModelVersion.model_id == Model.id)
            .join(
                DatasetVersion,
                Experiment.dataset_version_id == DatasetVersion.id,
            )
            .join(Dataset, DatasetVersion.dataset_id == Dataset.id)
            .join(
                EvaluationMetric,
                EvaluationMetric.experiment_id == Experiment.id,
            )
            .where(
                Experiment.status == "completed",
                Experiment.dataset_version_id == dataset_version_id,
                Experiment.experiment_type == experiment_type,
                EvaluationMetric.name == metric_name,
                EvaluationMetric.split == split,
            )
            .order_by(ordering, Experiment.id.asc())
            .limit(limit)
        )

        results = self.session.execute(
            statement
        ).mappings().all()

        return [
            {
                "rank": rank,
                **dict(result),
                "metric": metric_name,
                "split": split,
            }
            for rank, result in enumerate(results, start=1)
        ]