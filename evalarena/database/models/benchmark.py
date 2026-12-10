# Stores measured AI performance and resource usage.

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Float,
    Integer,
    ForeignKey,
    DateTime,
    CheckConstraint,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base

if TYPE_CHECKING:
    from evalarena.database.models.experiment import Experiment


class Benchmark(Base):

    __tablename__ = "benchmarks"

    __table_args__ = (
        CheckConstraint(
            "sample_count > 0",
            name="valid_sample_count",
        ),
        CheckConstraint(
            "average_latency_ms >= 0 AND "
            "average_latency_ms < 'Infinity'::float8",
            name="valid_average_latency",
        ),
        CheckConstraint(
            "p95_latency_ms >= 0 AND "
            "p95_latency_ms < 'Infinity'::float8",
            name="valid_p95_latency",
        ),
        CheckConstraint(
            "throughput >= 0 AND "
            "throughput < 'Infinity'::float8",
            name="valid_throughput",
        ),
        CheckConstraint(
            "memory_mb >= 0 AND "
            "memory_mb < 'Infinity'::float8",
            name="valid_memory",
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

    benchmark_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        index=True,
    )

    sample_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    average_latency_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    p95_latency_ms: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    throughput: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    throughput_unit: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )

    memory_mb: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    device: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    # Save additional benchmark-specific measurements.
    details: Mapped[dict] = mapped_column(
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
        back_populates="benchmarks",
    )
