"""Persist only public chat messages after output validation.

Existing sessions start with an uninitialized public projection. Their old
Hermes history is checked once, lazily, instead of copying unchecked drafts
as part of a SQL migration.
"""

import sqlalchemy as sa
from alembic import op

revision = "0015_public_chat_history"
down_revision = "0014_drop_external_data"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_sessions", sa.Column(
        "public_history_ready", sa.Boolean(), nullable=False, server_default=sa.false(),
    ))
    op.create_table(
        "public_chat_messages",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["agent_sessions.id"], ondelete="CASCADE"),
        sa.CheckConstraint("role IN ('user', 'assistant')", name="ck_public_chat_messages_role"),
    )
    op.create_index(
        "ix_public_chat_messages_session_order", "public_chat_messages", ["session_id", "id"],
    )


def downgrade() -> None:
    op.drop_index("ix_public_chat_messages_session_order", table_name="public_chat_messages")
    op.drop_table("public_chat_messages")
    op.drop_column("agent_sessions", "public_history_ready")
