# Stores registered AI models in the database.

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import String, Text, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base

if TYPE_CHECKING:
    from evalarena.database.models.model_version import ModelVersion



class Model(Base):

    __tablename__ = "models"

    # Unique identifier for each model.
    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    name: Mapped[str] = mapped_column(
        String(150),
        unique=True,
        nullable=False,
    )

    framework: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    model_type: Mapped[str] = mapped_column(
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

    # One model can have multiple versions.
    versions: Mapped[list["ModelVersion"]] = relationship(
        back_populates="model",
        passive_deletes="all",
    )
