# Tracks agent tool calls, failures and security decisions.

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Text,
    Float,
    Integer,
    ForeignKey,
    DateTime,
    CheckConstraint,
    UniqueConstraint,
    Index,
    func,
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalarena.database.base import Base

if TYPE_CHECKING:
    from evalarena.database.models.agent_run import AgentRun


class ToolExecution(Base):

    __tablename__ = "tool_executions"

    __table_args__ = (
        CheckConstraint(
            "status IN ('success', 'failed', 'rejected', 'timeout')",
            name="valid_status",
        ),
        CheckConstraint(
            "duration_ms >= 0 AND "
            "duration_ms < 'Infinity'::float8",
            name="valid_duration",
        ),
        CheckConstraint(
            "attempt >= 1",
            name="valid_attempt",
        ),
        CheckConstraint("sequence_number > 0", name="valid_sequence_number"),
        UniqueConstraint("agent_run_id", "sequence_number", name="uq_tool_executions_run_sequence"),
        UniqueConstraint(
            "agent_run_id",
            "call_id",
            "attempt",
            name="uq_tool_execution_call_attempt",
        ),
        Index(
            "ix_tool_executions_tool_status",
            "tool_name",
            "status",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    # Connect every tool execution to its agent run.
    agent_run_id: Mapped[UUID] = mapped_column(
        ForeignKey("agent_runs.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    # Retries share a call ID but have different attempts.
    call_id: Mapped[UUID] = mapped_column(
        nullable=False,
        default=uuid4,
    )

    agent_role: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    tool_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    attempt: Mapped[int] = mapped_column(
        Integer,
        default=1,
        server_default="1",
        nullable=False,
    )

    sequence_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

    duration_ms: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    # Only sanitized arguments and results should be stored.
    arguments: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    result: Mapped[dict | None] = mapped_column(
        JSONB(none_as_null=True),
        nullable=True,
    )

    error_type: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    security_details: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    agent_run: Mapped["AgentRun"] = relationship(
        back_populates="tool_executions",
    )
