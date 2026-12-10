# Stores training results, evaluation metrics and benchmarks.

import math
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from evalarena.database.models import (
    TrainingRun,
    EvaluationMetric,
    Benchmark,
)

from evalarena.database.repositories.base_repository import (
    BaseRepository,
)


class TrainingRunRepository(BaseRepository[TrainingRun]):

    def __init__(self, session: Session):

        super().__init__(session, TrainingRun)

    def get_by_experiment(
        self,
        experiment_id: UUID,
    ) -> list[TrainingRun]:

        statement = (
            select(TrainingRun)
            .where(
                TrainingRun.experiment_id == experiment_id
            )
            .order_by(
                TrainingRun.created_at.asc(),
                TrainingRun.id.asc(),
            )
        )

        return list(
            self.session.scalars(statement).all()
        )


class EvaluationMetricRepository(
    BaseRepository[EvaluationMetric]
):

    # These metrics use normalized scores between zero and one.
    NORMALIZED_METRICS = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "f1_score",
        "faithfulness",
        "relevance",
        "correctness",
        "exact_match",
        "token_f1",
        "mrr",
        "ndcg",
        "success_rate",
        "retrieval_hit_rate",
        "cache_hit_rate",
    }

    def __init__(self, session: Session):

        super().__init__(session, EvaluationMetric)

    def add_metric(
        self,
        experiment_id: UUID,
        name: str,
        value: float,
        split: str = "test",
        unit: str | None = None,
    ) -> EvaluationMetric:

        name = name.strip().lower()
        split = split.strip().lower()

        if not name or not split:
            raise ValueError("Metric name and split are required")

        # Reject invalid numerical values.
        if isinstance(value, bool):
            raise ValueError("Boolean metrics are not supported")

        if not isinstance(value, (int, float)):
            raise ValueError("Metric value must be numeric")

        if not math.isfinite(value):
            raise ValueError("Metric value must be finite")

        if name in self.NORMALIZED_METRICS:

            if not 0 <= value <= 1:
                raise ValueError(
                    f"{name} must be between 0 and 1"
                )

        return self.create(
            experiment_id=experiment_id,
            name=name,
            value=value,
            split=split,
            unit=unit,
        )

    def get_by_experiment(
        self,
        experiment_id: UUID,
    ) -> list[EvaluationMetric]:

        statement = (
            select(EvaluationMetric)
            .where(
                EvaluationMetric.experiment_id == experiment_id
            )
            .order_by(
                EvaluationMetric.name,
                EvaluationMetric.split,
            )
        )

        return list(
            self.session.scalars(statement).all()
        )


class BenchmarkRepository(BaseRepository[Benchmark]):

    def __init__(self, session: Session):

        super().__init__(session, Benchmark)

    def get_by_experiment(
        self,
        experiment_id: UUID,
    ) -> list[Benchmark]:

        statement = (
            select(Benchmark)
            .where(
                Benchmark.experiment_id == experiment_id
            )
            .order_by(
                Benchmark.created_at.asc(),
                Benchmark.id.asc(),
            )
        )

        return list(
            self.session.scalars(statement).all()
        )