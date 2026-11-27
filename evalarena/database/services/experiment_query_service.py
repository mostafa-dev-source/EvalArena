# Retrieves experiment results from PostgreSQL for API consumers.

from sqlalchemy import select, func
from sqlalchemy.orm import Session, selectinload

from evalarena.database.models import (
    Experiment,
    ModelVersion,
    DatasetVersion,
)


class ExperimentQueryService:

    def __init__(self, session: Session):

        self.session = session

    def serialize(self, experiment):

        configuration = experiment.configuration

        # Preserve the original format of imported experiments.
        if configuration.get("source") == "legacy_json":

            return dict(configuration["original_record"])

        # Retrieve testing accuracy when available.
        accuracy = next(
            (
                metric.value
                for metric in experiment.metrics
                if metric.name == "accuracy"
                and metric.split == "test"
            ),
            None,
        )

        training_time = (
            sum(
                run.training_seconds
                for run in experiment.training_runs
            )
            if experiment.training_runs
            else None
        )

        return {
            "experiment_id": experiment.id.hex,
            "model": experiment.model_version.model.name,
            "dataset": (
                experiment.dataset_version.dataset.name
                if experiment.dataset_version
                else None
            ),
            "accuracy": accuracy,
            "parameters": configuration.get("parameters", {}),
            "training_time": training_time,
            "inference_time": configuration.get(
                "inference_time_seconds"
            ),
            "timestamp": experiment.created_at.isoformat(),
        }

    def list_experiments(
        self,
        offset=0,
        limit=100,
    ):

        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination")

        # Load relationships efficiently to avoid N+1 queries.
        statement = (
            select(Experiment)
            .options(
                selectinload(Experiment.model_version)
                .selectinload(ModelVersion.model),

                selectinload(Experiment.dataset_version)
                .selectinload(DatasetVersion.dataset),

                selectinload(Experiment.metrics),
                selectinload(Experiment.training_runs),
            )
            .order_by(
                Experiment.created_at.desc(),
                Experiment.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        experiments = self.session.scalars(
            statement
        ).all()

        total = self.session.scalar(
            select(func.count())
            .select_from(Experiment)
        )

        return {
            "total": total,
            "experiments": [
                self.serialize(experiment)
                for experiment in experiments
            ],
        }