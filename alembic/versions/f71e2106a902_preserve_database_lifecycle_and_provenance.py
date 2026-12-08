# Preserves cancellation timestamps, evaluation provenance, and tool attempt order.

from alembic import op
import sqlalchemy as sa

revision = "f71e2106a902"
down_revision = "178d861e6c80"
branch_labels = None
depends_on = None

_PRIOR_EXECUTION_TIME = "finished_at IS NULL OR (started_at IS NOT NULL AND finished_at >= started_at)"


def upgrade() -> None:
    op.add_column("experiments", sa.Column("evaluation_protocol", sa.String(120), nullable=True))
    op.add_column("tool_executions", sa.Column("sequence_number", sa.Integer(), nullable=True))
    op.create_check_constraint(
        op.f("ck_tool_executions_valid_sequence_number"), "tool_executions", "sequence_number > 0",
    )
    op.create_unique_constraint(
        "uq_tool_executions_run_sequence", "tool_executions", ["agent_run_id", "sequence_number"],
    )
    for table in ("experiments", "agent_runs"):
        constraint = op.f(f"ck_{table}_valid_execution_time")
        op.drop_constraint(constraint, table, type_="check")
        op.create_check_constraint(
            constraint, table, _PRIOR_EXECUTION_TIME
            + " OR (status = 'cancelled' AND started_at IS NULL AND finished_at >= created_at)",
        )


def downgrade() -> None:
    # The old constraint cannot represent a run cancelled before it started.
    for table in ("experiments", "agent_runs"):
        constraint = op.f(f"ck_{table}_valid_execution_time")
        op.drop_constraint(constraint, table, type_="check")
        op.create_check_constraint(constraint, table, _PRIOR_EXECUTION_TIME)
    op.drop_constraint("uq_tool_executions_run_sequence", "tool_executions", type_="unique")
    op.drop_constraint(op.f("ck_tool_executions_valid_sequence_number"), "tool_executions", type_="check")
    op.drop_column("tool_executions", "sequence_number")
    op.drop_column("experiments", "evaluation_protocol")
