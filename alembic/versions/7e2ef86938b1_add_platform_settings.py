# Persists the administrator-controlled public registration setting.

import sqlalchemy as sa
from alembic import op

revision = "7e2ef86938b1"
down_revision = "a6b36667017c"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "platform_settings", sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("platform_settings")
