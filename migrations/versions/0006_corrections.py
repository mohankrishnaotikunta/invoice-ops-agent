"""corrections table: reviewer corrections to extracted fields (audit trail)

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-07 14:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "corrections",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("tenant_id", sa.String(40), nullable=False, server_default="piedmont"),
        sa.Column("invoice_id", sa.Integer(), sa.ForeignKey("invoices.id"), nullable=False),
        sa.Column("field", sa.String(40), nullable=False),
        sa.Column("old_value", sa.Text()),
        sa.Column("new_value", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text()),
        sa.Column("corrected_by", sa.String(100), nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("role IN ('clerk', 'manager')", name="ck_corrections_role"),
    )
    op.create_index("ix_corrections_tenant_id", "corrections", ["tenant_id"])
    op.create_index("ix_corrections_invoice_id", "corrections", ["invoice_id"])


def downgrade() -> None:
    op.drop_index("ix_corrections_invoice_id", table_name="corrections")
    op.drop_index("ix_corrections_tenant_id", table_name="corrections")
    op.drop_table("corrections")
