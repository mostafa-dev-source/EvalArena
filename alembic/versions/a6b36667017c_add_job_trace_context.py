# Carries initiating request and trace context through durable job dispatch.

import sqlalchemy as sa
from alembic import op

revision = "a6b36667017c"
down_revision = "bc4667b2ca10"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("request_id", sa.String(32)))
    op.add_column("jobs", sa.Column("traceparent", sa.String(80)))


def downgrade() -> None:
    op.drop_column("jobs", "traceparent")
    op.drop_column("jobs", "request_id")
