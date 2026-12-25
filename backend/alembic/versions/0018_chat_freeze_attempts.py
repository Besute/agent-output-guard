"""Persist chat freeze state and per-generation incident attempts."""

import sqlalchemy as sa
from alembic import op

revision = "0018_chat_freeze_attempts"
down_revision = "0017_guard_incident_evidence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_sessions", sa.Column("frozen_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "guard_incidents",
        sa.Column("attempt", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "guard_incidents",
        sa.Column("freeze_session_id", sa.Uuid(), nullable=True),
    )
    op.create_check_constraint(
        "ck_guard_incidents_attempt", "guard_incidents", "attempt >= 1 AND attempt <= 3"
    )
    # Existing rows are first-attempt blocked turns.
    # Keep pending human delivery and already acknowledged human receipts.
    op.execute("UPDATE guard_incidents SET encrypted_draft = NULL WHERE human_done_at IS NOT NULL")
    op.drop_index("ix_guard_incidents_ai_due", table_name="guard_incidents")
    op.drop_constraint("ck_guard_incidents_priority", "guard_incidents", type_="check")
    op.drop_constraint("ck_guard_incidents_attempts", "guard_incidents", type_="check")
    for column in ("ai_attempts", "ai_next_at", "ai_done_at", "ai_priority"):
        op.drop_column("guard_incidents", column)
    op.create_check_constraint("ck_guard_incidents_attempts", "guard_incidents", "human_attempts >= 0")


def downgrade() -> None:
    op.drop_constraint("ck_guard_incidents_attempts", "guard_incidents", type_="check")
    op.add_column("guard_incidents", sa.Column("ai_attempts", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("guard_incidents", sa.Column("ai_next_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()))
    # Do not replay old incidents to AI after schema rollback.
    op.add_column("guard_incidents", sa.Column("ai_done_at", sa.DateTime(timezone=True), nullable=True))
    op.execute("UPDATE guard_incidents SET ai_done_at = CURRENT_TIMESTAMP")
    op.add_column("guard_incidents", sa.Column("ai_priority", sa.String(16), nullable=True))
    op.create_index("ix_guard_incidents_ai_due", "guard_incidents", ["ai_done_at", "ai_next_at"])
    op.create_check_constraint("ck_guard_incidents_attempts", "guard_incidents", "ai_attempts >= 0 AND human_attempts >= 0")
    op.create_check_constraint("ck_guard_incidents_priority", "guard_incidents", "ai_priority IS NULL OR ai_priority IN ('normal', 'urgent')")
    op.drop_constraint("ck_guard_incidents_attempt", "guard_incidents", type_="check")
    op.drop_column("guard_incidents", "freeze_session_id")
    op.drop_column("guard_incidents", "attempt")
    op.drop_column("agent_sessions", "frozen_at")
