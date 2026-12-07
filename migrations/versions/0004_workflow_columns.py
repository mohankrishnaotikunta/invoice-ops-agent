"""workflow columns on invoices

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-07 09:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    jsonb = postgresql.JSONB(astext_type=sa.Text())
    op.add_column("invoices", sa.Column("decision", jsonb, nullable=True))
    op.add_column("invoices", sa.Column("contract_findings", jsonb, nullable=True))
    op.add_column("invoices", sa.Column("thread_id", sa.String(80), nullable=True))


def downgrade() -> None:
    op.drop_column("invoices", "thread_id")
    op.drop_column("invoices", "contract_findings")
    op.drop_column("invoices", "decision")
