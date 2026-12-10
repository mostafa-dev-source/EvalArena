# Tracks dataset versions for reproducible AI experiments.

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Text,
    BigInteger,
    ForeignKey,
    DateTime,
    UniqueConstraint,
    CheckConstraint,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base

if TYPE_CHECKING:
    from evalarena.database.models.dataset import Dataset


class DatasetVersion(Base):

    __tablename__ = "dataset_versions"

    __table_args__ = (
        UniqueConstraint(
            "dataset_id",
            "version",
            name="uq_dataset_versions_dataset_version",
        ),
        CheckConstraint(
            "total_samples > 0",
            name="valid_total_samples",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    dataset_id: Mapped[UUID] = mapped_column(
        ForeignKey("datasets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    total_samples: Mapped[int | None] = mapped_column(
        BigInteger,
        nullable=True,
    )

    artifact_path: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    # Identify the exact dataset contents using a hash.
    checksum: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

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

    dataset: Mapped["Dataset"] = relationship(
        back_populates="versions",
    )
