"""Add optional encrypted evidence to the private incident queue."""

import sqlalchemy as sa
from alembic import op

revision = "0017_guard_incident_evidence"
down_revision = "0016_guard_incidents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("guard_incidents", sa.Column("encrypted_draft", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("guard_incidents", "encrypted_draft")
