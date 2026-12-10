# Adds durable dispatch scheduling and request identity to jobs.

import sqlalchemy as sa
from alembic import op

revision = "eb3565e1bd90"
down_revision = "193a54b852e7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("dispatch_after", sa.DateTime(timezone=True),
                                   server_default=sa.func.now(), nullable=False))
    op.add_column("jobs", sa.Column("dispatch_count", sa.Integer(), server_default="0", nullable=False))
    op.add_column("jobs", sa.Column("idempotency_token", sa.String(64)))
    op.create_unique_constraint(op.f("uq_jobs_idempotency_token"), "jobs", ["idempotency_token"])
    op.create_index("ix_jobs_dispatch_due", "jobs", ["status", "dispatch_after"])


def downgrade() -> None:
    op.drop_index("ix_jobs_dispatch_due", table_name="jobs")
    op.drop_constraint(op.f("uq_jobs_idempotency_token"), "jobs", type_="unique")
    for column in ("idempotency_token", "dispatch_count", "dispatch_after"):
        op.drop_column("jobs", column)
