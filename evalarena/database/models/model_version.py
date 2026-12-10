# Tracks trained, fine-tuned and optimized AI model versions.

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Text,
    ForeignKey,
    DateTime,
    BigInteger,
    CheckConstraint,
    UniqueConstraint,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base
from evalarena.database.models.model import Model


class ModelVersion(Base):

    __tablename__ = "model_versions"

    # Prevent duplicate versions and invalid measurements.
    __table_args__ = (
        UniqueConstraint(
            "model_id",
            "version",
            name="uq_model_versions_model_version",
        ),
        CheckConstraint(
            "parameter_count >= 0",
            name="valid_parameter_count",
        ),
        CheckConstraint(
            "size_bytes >= 0",
            name="valid_model_size",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    # Connect this version to its original model.
    model_id: Mapped[UUID] = mapped_column(
        ForeignKey("models.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    # Store the location of model weights.
    artifact_path: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    parameter_count: Mapped[int | None] = mapped_column(
        BigInteger,
        nullable=True,
    )

    size_bytes: Mapped[int | None] = mapped_column(
        BigInteger,
        nullable=True,
    )

    # Store flexible model configurations.
    configuration: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Access the parent model through SQLAlchemy.
    model: Mapped["Model"] = relationship(
        back_populates="versions",
    )