"""Per-client configuration. Adding a client means adding a YAML file here (plus an ERP adapter
if its ERP is a new kind of system), not changing the workflow.

`TenantConfig` is strict: unknown keys, wrong types, a missing field or an impossible value all
raise `TenantConfigError` with the file name and the problem, at load time. A typo in a tolerance
must stop the service from starting, not silently use a default on real invoices.
"""

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.approval import ApprovalPolicy
from app.checks import CheckConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config" / "tenants"
ROOT = Path(__file__).resolve().parents[1]

# The check groups a tenant may switch off. The injection scan (`suspicious_content`) is not on
# the list on purpose: no client can turn safety off by configuration.
CHECK_NAMES = ("po", "quantities", "prices", "unlisted", "totals", "duplicate", "bank")


class TenantConfigError(Exception):
    pass


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ApprovalConfig(Strict):
    manager_threshold: Decimal = Field(gt=0)
    two_approver_threshold: Decimal | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> "ApprovalConfig":
        if self.two_approver_threshold is not None and self.two_approver_threshold <= 0:
            raise ValueError("two_approver_threshold must be positive")
        return self


class ChecksConfig(Strict):
    price_tolerance_pct: Decimal = Field(ge=0, le=100)
    total_tolerance: Decimal = Field(ge=0)
    enabled: list[Literal["po", "quantities", "prices", "unlisted", "totals", "duplicate", "bank"]]

    @model_validator(mode="after")
    def _no_repeats(self) -> "ChecksConfig":
        if len(set(self.enabled)) != len(self.enabled):
            raise ValueError("enabled lists a check twice")
        return self


class MockApiErp(Strict):
    adapter: Literal["mock_api"]
    base_url: str | None = None  # None: the ERP_BASE_URL setting


class CsvFields(Strict):
    """Our names on the left; the client's CSV column headings on the right."""

    po_number: str
    po_vendor_code: str
    po_status: str
    po_currency: str
    po_sku: str
    po_description: str
    po_quantity: str
    po_unit_price: str
    receipt_po_number: str
    receipt_sku: str
    receipt_quantity: str
    vendor_code: str
    vendor_name: str
    vendor_bank_last4: str
    vendor_phone: str


class CsvFiles(Strict):
    purchase_orders: str
    receipts: str
    vendors: str
    payments: str


class CsvErp(Strict):
    adapter: Literal["csv"]
    directory: str
    files: CsvFiles
    fields: CsvFields


ErpConfig = Annotated[MockApiErp | CsvErp, Field(discriminator="adapter")]


class TenantConfig(Strict):
    tenant_id: str = Field(pattern=r"^[a-z][a-z0-9_]{1,38}$")
    name: str = Field(min_length=1)
    approval: ApprovalConfig
    checks: ChecksConfig
    erp: ErpConfig

    def check_config(self) -> CheckConfig:
        return CheckConfig(
            price_tolerance_pct=self.checks.price_tolerance_pct,
            total_tolerance=self.checks.total_tolerance,
            manager_approval_threshold=self.approval.manager_threshold,
        )

    def policy(self) -> ApprovalPolicy:
        return ApprovalPolicy(self.approval.manager_threshold, self.approval.two_approver_threshold)

    def enabled(self, check: str) -> bool:
        return check in self.checks.enabled


def parse_tenant(text: str, source: str = "<string>") -> TenantConfig:
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise TenantConfigError(f"{source}: not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise TenantConfigError(f"{source}: expected a mapping at the top level")
    try:
        return TenantConfig.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        raise TenantConfigError(f"{source}: {problems}") from exc


def load_tenant(tenant_id: str, directory: Path = CONFIG_DIR) -> TenantConfig:
    if not tenant_id.replace("_", "").isalnum():  # never build a path from odd input
        raise TenantConfigError(f"invalid tenant id {tenant_id!r}")
    path = directory / f"{tenant_id}.yaml"
    if not path.exists():
        raise TenantConfigError(f"no configuration for tenant {tenant_id!r} ({path})")
    config = parse_tenant(path.read_text(encoding="utf-8"), str(path))
    if config.tenant_id != tenant_id:
        raise TenantConfigError(
            f"{path}: tenant_id is {config.tenant_id!r} but the file is named {tenant_id!r}"
        )
    return config


def available_tenants(directory: Path = CONFIG_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.yaml"))
