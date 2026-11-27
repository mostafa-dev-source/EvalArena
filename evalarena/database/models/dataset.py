# Stores registered training and evaluation datasets.

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import String, Text, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base


class Dataset(Base):

    __tablename__ = "datasets"

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    name: Mapped[str] = mapped_column(
        String(150),
        unique=True,
        nullable=False,
    )

    task_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # One dataset can have multiple versions.
    versions: Mapped[list["DatasetVersion"]] = relationship(
        back_populates="dataset",
        passive_deletes="all",
    )