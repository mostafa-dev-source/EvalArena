# Manages agent runs, tool executions and reliability statistics.

import math

from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.orm import Session, selectinload

from evalarena.agents.security import redact
from evalarena.api.security_context import visible_to_principal

from evalarena.database.models import (
    AgentRun,
    ToolExecution,
)

from evalarena.database.repositories.base_repository import (
    BaseRepository,
)


class AgentRunRepository(BaseRepository[AgentRun]):

    ALLOWED_TRANSITIONS = {
        "pending": {"running", "cancelled"},
        "running": {"completed", "failed", "cancelled"},
        "completed": set(),
        "failed": set(),
        "cancelled": set(),
    }

    def __init__(self, session: Session):

        super().__init__(session, AgentRun)

    def create(self, **data) -> AgentRun:

        # Sanitize sensitive information before storage.
        return super().create(**redact(data))

    def get_details(
        self,
        run_id: UUID,
    ) -> AgentRun | None:

        # Load the agent run and its tool execution history.
        statement = (
            select(AgentRun)
            .where(AgentRun.id == run_id)
            .options(
                selectinload(AgentRun.tool_executions)
            )
            .execution_options(populate_existing=True)
        )

        return self.session.scalars(
            statement
        ).one_or_none()

    def update_status(
        self,
        run_id: UUID,
        new_status: str,
        accepted: bool | None = None,
        duration_ms: float | None = None,
        report: dict | None = None,
        error_message: str | None = None,
    ) -> AgentRun:

        # Lock the agent run during status changes.
        statement = (
            select(AgentRun)
            .where(AgentRun.id == run_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        run = self.session.scalars(
            statement
        ).one_or_none()

        if run is None:
            raise LookupError("Agent run not found")

        if new_status not in self.ALLOWED_TRANSITIONS[run.status]:

            raise ValueError(
                f"Invalid transition: "
                f"{run.status} -> {new_status}"
            )

        if duration_ms is not None:

            if (
                isinstance(duration_ms, bool)
                or not isinstance(duration_ms, (int, float))
                or not math.isfinite(duration_ms)
                or duration_ms < 0
            ):
                raise ValueError("Invalid duration")

        if accepted is not None:

            if not isinstance(accepted, bool):
                raise ValueError("Accepted must be boolean")

            if new_status not in ("completed", "failed", "cancelled"):
                raise ValueError(
                    "Reviewer decision requires a terminal run"
                )

        now = datetime.now(timezone.utc)

        if new_status == "running":

            run.started_at = now

        if new_status in {
            "completed",
            "failed",
            "cancelled",
        }:

            run.finished_at = now

        if duration_ms is not None:

            run.duration_ms = duration_ms

        elif run.finished_at is not None and run.started_at is not None:

            run.duration_ms = (
                run.finished_at - run.started_at
            ).total_seconds() * 1000

        if accepted is not None:
            run.accepted = accepted

        if report is not None:
            run.report = redact(report)

        if new_status == "failed":

            run.error_message = redact(
                error_message or "Agent execution failed"
            )

        run.status = new_status

        self.session.flush()

        return run

    def filter_runs(
        self,
        status: str | None = None,
        agent_name: str | None = None,
        engine: str | None = None,
        accepted: bool | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[AgentRun]:

        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination")

        statement = visible_to_principal(select(AgentRun), AgentRun)

        if status is not None:

            if status not in self.ALLOWED_TRANSITIONS:
                raise ValueError("Invalid status")

            statement = statement.where(
                AgentRun.status == status
            )

        if agent_name is not None:

            statement = statement.where(
                AgentRun.agent_name == agent_name
            )

        if engine is not None:

            statement = statement.where(
                AgentRun.engine == engine
            )

        if accepted is not None:

            statement = statement.where(
                AgentRun.accepted == accepted
            )

        statement = (
            statement
            .order_by(
                AgentRun.created_at.desc(),
                AgentRun.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(
            self.session.scalars(statement).all()
        )

    def get_statistics(self) -> dict:

        # Calculate agent statistics directly in PostgreSQL.
        statement = select(

            func.count(AgentRun.id).label("total_runs"),

            func.count(AgentRun.id)
            .filter(AgentRun.status == "completed")
            .label("completed_runs"),

            func.count(AgentRun.id)
            .filter(AgentRun.status == "failed")
            .label("failed_runs"),

            func.count(AgentRun.id)
            .filter(AgentRun.status == "cancelled")
            .label("cancelled_runs"),

            func.count(AgentRun.id)
            .filter(AgentRun.status == "completed", AgentRun.accepted.is_(True))
            .label("accepted_runs"),

            func.count(AgentRun.id)
            .filter(
                AgentRun.status == "completed",
                AgentRun.accepted.is_not(None),
            )
            .label("reviewed_runs"),

            func.avg(AgentRun.duration_ms)
            .filter(AgentRun.status == "completed")
            .label("average_duration_ms"),
        )

        result = dict(
            self.session.execute(visible_to_principal(statement, AgentRun)).mappings().one()
        )

        reviewed = result["reviewed_runs"]

        result["acceptance_rate"] = (
            result["accepted_runs"] / reviewed
            if reviewed
            else None
        )

        return result


class ToolExecutionRepository(BaseRepository[ToolExecution]):

    VALID_STATUSES = {
        "success",
        "failed",
        "rejected",
        "timeout",
    }

    def __init__(self, session: Session):

        super().__init__(session, ToolExecution)

    def create(self, **data) -> ToolExecution:

        # Apply security redaction to every repository insertion.
        return super().create(**redact(data))

    def record_execution(
        self,
        agent_run_id: UUID,
        agent_role: str,
        tool_name: str,
        status: str,
        duration_ms: float,
        arguments: dict | None = None,
        result: dict | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        security_details: dict | None = None,
        call_id: UUID | None = None,
        attempt: int = 1,
        sequence_number: int | None = None,
    ) -> ToolExecution:

        if status not in self.VALID_STATUSES:
            raise ValueError("Invalid tool status")

        if (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, (int, float))
            or not math.isfinite(duration_ms)
            or duration_ms < 0
        ):
            raise ValueError("Invalid duration")

        if (
            isinstance(attempt, bool)
            or not isinstance(attempt, int)
            or attempt < 1
        ):
            raise ValueError("Invalid attempt")

        if attempt > 1 and call_id is None:
            raise ValueError("Retries require a call ID")

        if not agent_role.strip() or not tool_name.strip():
            raise ValueError("Agent role and tool name are required")

        # Prevent recording new executions after a run finishes.
        statement = (
            select(AgentRun)
            .where(AgentRun.id == agent_run_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        run = self.session.scalars(
            statement
        ).one_or_none()

        if run is None:
            raise LookupError("Agent run not found")

        if run.status != "running":
            raise ValueError("Agent run is not running")

        if sequence_number is not None and (type(sequence_number) is not int or sequence_number < 1):
            raise ValueError("Invalid tool sequence number")
        if call_id is not None:
            previous = self.session.scalar(select(ToolExecution).where(
                ToolExecution.agent_run_id == agent_run_id, ToolExecution.call_id == call_id,
            ).order_by(ToolExecution.attempt.desc()).limit(1))
            if attempt == 1 and previous is not None:
                raise ValueError("Tool call already recorded")
            if attempt > 1 and (
                previous is None or previous.attempt + 1 != attempt
                or previous.status not in ("failed", "timeout")
                or previous.tool_name != tool_name or previous.agent_role != agent_role
                or (sequence_number is not None and previous.sequence_number is not None
                    and sequence_number <= previous.sequence_number)
            ):
                raise ValueError("Retry does not follow a matching failed attempt")

        data = {
            "agent_run_id": agent_run_id,
            "agent_role": agent_role,
            "tool_name": tool_name,
            "status": status,
            "duration_ms": duration_ms,
            "arguments": arguments or {},
            "result": result,
            "error_type": error_type,
            "error_message": error_message,
            "security_details": security_details or {},
            "attempt": attempt,
            "sequence_number": sequence_number,
        }

        if call_id is not None:
            data["call_id"] = call_id

        return self.create(**data)

    def get_by_run(
        self,
        run_id: UUID,
        offset: int = 0,
        limit: int = 100,
    ) -> list[ToolExecution]:

        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination")

        statement = (
            select(ToolExecution)
            .where(ToolExecution.agent_run_id == run_id)
            .order_by(
                ToolExecution.sequence_number.asc().nulls_first(),
                ToolExecution.created_at.asc(),
                ToolExecution.id.asc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(
            self.session.scalars(statement).all()
        )

    def get_tool_statistics(
        self,
        run_id: UUID | None = None,
    ) -> list[dict]:

        # Group executions by tool and calculate reliability.
        statement = select(

            ToolExecution.tool_name,

            func.count(ToolExecution.id)
            .label("total_calls"),
            func.count(func.distinct(func.row(ToolExecution.agent_run_id, ToolExecution.call_id)))
            .label("logical_calls"),

            func.count(ToolExecution.id)
            .filter(ToolExecution.status == "success")
            .label("successful_calls"),

            func.count(ToolExecution.id)
            .filter(ToolExecution.status == "failed")
            .label("failed_calls"),

            func.count(ToolExecution.id)
            .filter(ToolExecution.status == "rejected")
            .label("rejected_calls"),

            func.count(ToolExecution.id)
            .filter(ToolExecution.status == "timeout")
            .label("timeout_calls"),

            func.count(ToolExecution.id)
            .filter(ToolExecution.attempt > 1)
            .label("retry_attempts"),

            func.avg(ToolExecution.duration_ms)
            .filter(ToolExecution.status != "rejected")
            .label("average_latency_ms"),

            func.percentile_cont(0.95)
            .within_group(ToolExecution.duration_ms)
            .filter(ToolExecution.status != "rejected")
            .label("p95_latency_ms"),
        )

        statement = visible_to_principal(statement.join(AgentRun, AgentRun.id == ToolExecution.agent_run_id), AgentRun)
        if run_id is not None:

            statement = statement.where(
                ToolExecution.agent_run_id == run_id
            )

        statement = (
            statement
            .group_by(ToolExecution.tool_name)
            .order_by(ToolExecution.tool_name)
        )

        results = self.session.execute(
            statement
        ).mappings().all()

        statistics = []

        for row in results:

            item = dict(row)
            item["total_attempts"] = item["total_calls"]
            item["executed_attempts"] = item["total_attempts"] - item["rejected_calls"]

            item["request_success_rate"] = item["successful_calls"] / item["total_attempts"]
            item["success_rate"] = (
                item["successful_calls"] / item["executed_attempts"]
                if item["executed_attempts"] else None
            )
            item["rejection_rate"] = (
                item["rejected_calls"]
                / item["total_calls"]
            )

            statistics.append(item)

        return statistics
