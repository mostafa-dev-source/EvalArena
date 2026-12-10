# Stores multi-agent execution history and evaluation results.

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Text,
    Float,
    Boolean,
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
    from evalarena.database.models.experiment import Experiment
    from evalarena.database.models.tool_execution import ToolExecution


class AgentRun(Base):

    __tablename__ = "agent_runs"

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', "
            "'failed', 'cancelled')",
            name="valid_status",
        ),
        CheckConstraint(
            "duration_ms >= 0 AND "
            "duration_ms < 'Infinity'::float8",
            name="valid_duration",
        ),
        CheckConstraint(
            "finished_at IS NULL OR "
            "(started_at IS NOT NULL AND finished_at >= started_at) OR "
            "(status = 'cancelled' AND started_at IS NULL AND finished_at >= created_at)",
            name="valid_execution_time",
        ),
        Index(
            "ix_agent_runs_status_created",
            "status",
            "created_at",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    # Agent runs can also operate independently.
    experiment_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("experiments.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )

    owner_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), index=True,
    )

    agent_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    engine: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    objective: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        default="pending",
        server_default="pending",
        nullable=False,
    )

    accepted: Mapped[bool | None] = mapped_column(
        Boolean,
        nullable=True,
    )

    duration_ms: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    # Store the agent configuration and execution plan.
    configuration: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    plan: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    # Store sanitized execution and reviewer reports.
    report: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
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

    experiment: Mapped["Experiment | None"] = relationship()

    tool_executions: Mapped[list["ToolExecution"]] = relationship(
        back_populates="agent_run",
        passive_deletes="all",
    )
