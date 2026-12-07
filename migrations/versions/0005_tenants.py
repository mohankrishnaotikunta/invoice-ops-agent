"""tenant_id on the core tables

Existing rows belong to the first client, piedmont. Uniqueness that used to be global (vendor
code, PO number, file hash) is now per tenant: two clients can share a PO number or even receive
the same file without colliding.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-07 11:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = ["vendors", "purchase_orders", "invoices", "payments", "contract_chunks"]


def upgrade() -> None:
    for table in TABLES:
        op.add_column(
            table,
            sa.Column("tenant_id", sa.String(40), nullable=False, server_default="piedmont"),
        )
        op.create_index(f"ix_{table}_tenant_id", table, ["tenant_id"])
    op.drop_constraint("vendors_vendor_code_key", "vendors", type_="unique")
    op.create_unique_constraint("uq_vendors_tenant_code", "vendors", ["tenant_id", "vendor_code"])
    op.drop_constraint("purchase_orders_po_number_key", "purchase_orders", type_="unique")
    op.create_unique_constraint(
        "uq_purchase_orders_tenant_po", "purchase_orders", ["tenant_id", "po_number"]
    )
    op.drop_constraint("invoices_file_hash_key", "invoices", type_="unique")
    op.create_unique_constraint(
        "uq_invoices_tenant_file_hash", "invoices", ["tenant_id", "file_hash"]
    )


def downgrade() -> None:
    op.drop_constraint("uq_invoices_tenant_file_hash", "invoices", type_="unique")
    op.create_unique_constraint("invoices_file_hash_key", "invoices", ["file_hash"])
    op.drop_constraint("uq_purchase_orders_tenant_po", "purchase_orders", type_="unique")
    op.create_unique_constraint("purchase_orders_po_number_key", "purchase_orders", ["po_number"])
    op.drop_constraint("uq_vendors_tenant_code", "vendors", type_="unique")
    op.create_unique_constraint("vendors_vendor_code_key", "vendors", ["vendor_code"])
    for table in reversed(TABLES):
        op.drop_index(f"ix_{table}_tenant_id", table_name=table)
        op.drop_column(table, "tenant_id")
