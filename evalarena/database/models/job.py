# Defines persistent background job records in PostgreSQL.

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from evalarena.database.base import Base
from evalarena.jobs.job_status import JobStatus


class Job(Base):

    __tablename__ = "jobs"

    __table_args__ = (

        CheckConstraint(
            "status IN ('pending', 'queued', 'running', "
            "'retrying', 'completed', 'failed', 'cancelled')",
            name="valid_job_status",
        ),

        CheckConstraint(
            "progress >= 0 AND progress <= 100",
            name="valid_job_progress",
        ),

        CheckConstraint(
            "priority >= 0 AND priority <= 9",
            name="valid_job_priority",
        ),

        CheckConstraint(
            "attempt_count >= 0",
            name="valid_attempt_count",
        ),

        CheckConstraint(
            "max_retries >= 0 AND max_retries <= 10",
            name="valid_max_retries",
        ),

        CheckConstraint(
            "attempt_count <= max_retries + 1",
            name="valid_attempt_budget",
        ),

        CheckConstraint(
            "status != 'completed' OR progress = 100",
            name="completed_job_progress",
        ),

        CheckConstraint(
            "finished_at IS NULL OR started_at IS NULL "
            "OR finished_at >= started_at",
            name="valid_job_execution_period",
        ),

        CheckConstraint(
            "(status IN ('completed', 'failed', 'cancelled')) "
            "= (finished_at IS NOT NULL)",
            name="valid_terminal_timestamp",
        ),

        Index(
            "ix_jobs_status_created_at",
            "status",
            "created_at",
        ),

        Index(
            "ix_jobs_status_heartbeat_at",
            "status",
            "heartbeat_at",
        ),
        Index("ix_jobs_dispatch_due", "status", "dispatch_after"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    owner_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), index=True,
    )

    task_id: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        nullable=False,
        default=lambda: str(uuid4()),
    )

    job_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        default=JobStatus.PENDING.value,
        server_default=JobStatus.PENDING.value,
        nullable=False,
    )

    priority: Mapped[int] = mapped_column(
        Integer,
        default=5,
        server_default="5",
        nullable=False,
    )

    progress: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
    )

    attempt_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
    )

    max_retries: Mapped[int] = mapped_column(
        Integer,
        default=3,
        server_default="3",
        nullable=False,
    )

    configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    result: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB(none_as_null=True),
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    cancellation_requested: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default="false",
        nullable=False,
    )

    # Connect background jobs to existing AI experiments.
    experiment_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("experiments.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )

    # Connect background jobs to existing agent runs.
    agent_run_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("agent_runs.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    queued_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    dispatch_after: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False,
    )
    dispatch_count: Mapped[int] = mapped_column(Integer, server_default="0", nullable=False)
    idempotency_token: Mapped[str | None] = mapped_column(String(64), unique=True)
    request_id: Mapped[str | None] = mapped_column(String(32))
    traceparent: Mapped[str | None] = mapped_column(String(80))
