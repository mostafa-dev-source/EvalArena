# Stores training results, hyperparameters and loss history.

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    ForeignKey,
    Float,
    Integer,
    Boolean,
    DateTime,
    CheckConstraint,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base

if TYPE_CHECKING:
    from evalarena.database.models.experiment import Experiment


class TrainingRun(Base):

    __tablename__ = "training_runs"

    __table_args__ = (
        CheckConstraint(
            "epochs_trained >= 0",
            name="valid_epochs",
        ),
        CheckConstraint(
            "training_seconds >= 0 AND "
            "training_seconds < 'Infinity'::float8",
            name="valid_training_time",
        ),
        CheckConstraint(
            "best_validation_loss >= 0 AND "
            "best_validation_loss < 'Infinity'::float8",
            name="valid_validation_loss",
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

    epochs_trained: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    training_seconds: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    best_validation_loss: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    stopped_early: Mapped[bool | None] = mapped_column(
        Boolean,
        nullable=True,
    )

    # Save learning rate, batch size and other parameters.
    hyperparameters: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    # Save training and validation loss across epochs.
    history: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    experiment: Mapped["Experiment"] = relationship(
        back_populates="training_runs",
    )
