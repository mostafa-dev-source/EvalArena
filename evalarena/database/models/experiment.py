# Stores AI experiments and connects models with datasets.

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Text,
    ForeignKey,
    DateTime,
    CheckConstraint,
    Index,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base

if TYPE_CHECKING:
    from evalarena.database.models.benchmark import Benchmark
    from evalarena.database.models.dataset_version import DatasetVersion
    from evalarena.database.models.evaluation_metric import EvaluationMetric
    from evalarena.database.models.model_version import ModelVersion
    from evalarena.database.models.training_run import TrainingRun


class Experiment(Base):

    __tablename__ = "experiments"

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'cancelled')",
            name="valid_status",
        ),
        CheckConstraint(
            "finished_at IS NULL OR "
            "(started_at IS NOT NULL AND finished_at >= started_at) OR "
            "(status = 'cancelled' AND started_at IS NULL AND finished_at >= created_at)",
            name="valid_execution_time",
        ),
        Index(
            "ix_experiments_status_created",
            "status",
            "created_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    owner_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), index=True,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    # Identify the exact model and dataset versions.
    model_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("model_versions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    dataset_version_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )

    experiment_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        index=True,
    )

    evaluation_protocol: Mapped[str | None] = mapped_column(String(120), nullable=True)

    status: Mapped[str] = mapped_column(
        String(20),
        default="pending",
        server_default="pending",
        nullable=False,
    )

    # Save parameters needed to reproduce the experiment.
    configuration: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    model_version: Mapped["ModelVersion"] = relationship()

    dataset_version: Mapped["DatasetVersion | None"] = relationship()

    training_runs: Mapped[list["TrainingRun"]] = relationship(
        back_populates="experiment",
        passive_deletes="all",
    )

    metrics: Mapped[list["EvaluationMetric"]] = relationship(
        back_populates="experiment",
        passive_deletes="all",
    )

    benchmarks: Mapped[list["Benchmark"]] = relationship(
        back_populates="experiment",
        passive_deletes="all",
    )
