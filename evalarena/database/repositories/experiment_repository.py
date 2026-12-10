# Manages AI experiments, lifecycle transitions and database leaderboards.

from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from evalarena.api.security_context import visible_to_principal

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
        *,
        evaluation_protocol: str | None = None,
        model_version_id: UUID | None = None,
        offset: int = 0,
        unique_models: bool = False,
    ) -> list[dict]:
        statement = self.leaderboard_statement(
            dataset_version_id, metric_name, split, experiment_type, higher_is_better, limit,
            evaluation_protocol=evaluation_protocol, model_version_id=model_version_id, offset=offset,
            unique_models=unique_models,
        )
        return [dict(row) for row in self.session.execute(statement).mappings()]

    @staticmethod
    def leaderboard_statement(
        dataset_version_id: UUID, metric_name: str = "accuracy", split: str = "test",
        experiment_type: str = "classification", higher_is_better: bool = True, limit: int = 10,
        *, evaluation_protocol: str | None = None, model_version_id: UUID | None = None,
        offset: int = 0, unique_models: bool = False,
    ):
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Invalid leaderboard pagination")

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
                EvaluationMetric.name.label("metric"),
                EvaluationMetric.split.label("split"),
                Experiment.evaluation_protocol,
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
                Experiment.evaluation_protocol == evaluation_protocol,
                Experiment.evaluation_protocol.is_not(None),
                DatasetVersion.configuration["version_verified"].as_boolean().is_(True),
                ModelVersion.configuration["version_verified"].as_boolean().is_(True),
                EvaluationMetric.name == metric_name,
                EvaluationMetric.split == split,
            )
        )

        statement = visible_to_principal(statement, Experiment)
        if model_version_id is not None:
            statement = statement.where(Experiment.model_version_id == model_version_id)
        if unique_models:
            statement = statement.add_columns(func.row_number().over(
                partition_by=Model.id, order_by=(ordering, Experiment.id.asc()),
            ).label("model_position"))
        candidates = statement.subquery()
        ranked_order = candidates.c.score.desc() if higher_is_better else candidates.c.score.asc()
        columns = [column for column in candidates.c if column.key != "model_position"]
        ranked = select(*columns, func.rank().over(order_by=ranked_order).label("rank"))
        if unique_models:
            ranked = ranked.where(candidates.c.model_position == 1)
        return ranked.order_by(ranked_order, candidates.c.experiment_id).offset(offset).limit(limit)
