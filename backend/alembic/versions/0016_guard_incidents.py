"""Add a private, metadata-only queue for output incidents."""

import sqlalchemy as sa
from alembic import op

revision = "0016_guard_incidents"
down_revision = "0015_public_chat_history"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "guard_incidents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("channel", sa.String(16), nullable=False),
        sa.Column("stage", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("ai_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("ai_next_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("ai_done_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ai_priority", sa.String(16), nullable=True),
        sa.Column("human_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("human_next_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("human_done_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("channel IN ('web', 'telegram')", name="ck_guard_incidents_channel"),
        sa.CheckConstraint("stage IN ('rules', 'path', 'translation', 'semantic')", name="ck_guard_incidents_stage"),
        sa.CheckConstraint("ai_priority IS NULL OR ai_priority IN ('normal', 'urgent')", name="ck_guard_incidents_priority"),
        sa.CheckConstraint("ai_attempts >= 0 AND human_attempts >= 0", name="ck_guard_incidents_attempts"),
    )
    op.create_index("ix_guard_incidents_ai_due", "guard_incidents", ["ai_done_at", "ai_next_at"])
    op.create_index("ix_guard_incidents_human_due", "guard_incidents", ["human_done_at", "human_next_at"])


def downgrade() -> None:
    op.drop_index("ix_guard_incidents_human_due", table_name="guard_incidents")
    op.drop_index("ix_guard_incidents_ai_due", table_name="guard_incidents")
    op.drop_table("guard_incidents")
