# Stores evaluation metrics for different types of AI models.

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Float,
    ForeignKey,
    DateTime,
    CheckConstraint,
    UniqueConstraint,
    Index,
    func,
)

from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base

if TYPE_CHECKING:
    from evalarena.database.models.experiment import Experiment


class EvaluationMetric(Base):

    __tablename__ = "evaluation_metrics"

    __table_args__ = (
        UniqueConstraint(
            "experiment_id",
            "name",
            "split",
            name="uq_evaluation_metric_experiment_name_split",
        ),
        CheckConstraint(
            "value > '-Infinity'::float8 AND "
            "value < 'Infinity'::float8",
            name="finite_metric_value",
        ),
        Index(
            "ix_evaluation_metrics_name_split_value",
            "name",
            "split",
            "value",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    experiment_id: Mapped[UUID] = mapped_column(
        ForeignKey("experiments.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    # Examples: accuracy, perplexity, faithfulness.
    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    value: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    # Identify which dataset split was evaluated.
    split: Mapped[str] = mapped_column(
        String(30),
        default="test",
        server_default="test",
        nullable=False,
    )

    unit: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    experiment: Mapped["Experiment"] = relationship(
        back_populates="metrics",
    )
