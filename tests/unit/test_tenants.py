from decimal import Decimal
from pathlib import Path

import pytest

from app.tenants import (
    CsvErp,
    MockApiErp,
    TenantConfigError,
    available_tenants,
    load_tenant,
    parse_tenant,
)

VALID = """
tenant_id: acme
name: Acme Clinic
approval: {manager_threshold: 5000, two_approver_threshold: null}
checks:
  price_tolerance_pct: 1.5
  total_tolerance: 0.01
  enabled: [po, totals]
erp: {adapter: mock_api}
"""


def test_the_two_shipped_tenants_load() -> None:
    assert available_tenants() == ["lowcountry", "piedmont"]
    piedmont, lowcountry = load_tenant("piedmont"), load_tenant("lowcountry")
    assert isinstance(piedmont.erp, MockApiErp) and isinstance(lowcountry.erp, CsvErp)
    assert piedmont.policy().two_approver_threshold is None
    assert lowcountry.policy().two_approver_threshold == Decimal("5000")  # two approvers above it
    assert lowcountry.check_config().price_tolerance_pct == Decimal("3")


def test_a_valid_file_becomes_exact_decimals_and_switches() -> None:
    tenant = parse_tenant(VALID)
    assert tenant.check_config().price_tolerance_pct == Decimal("1.5")
    assert tenant.enabled("po") and not tenant.enabled("bank")


@pytest.mark.parametrize(
    ("find", "replace", "message"),
    [
        ("price_tolerance_pct: 1.5", "price_tolerence_pct: 1.5", "price_tolerance_pct"),  # typo
        ("price_tolerance_pct: 1.5", "price_tolerance_pct: -1", "price_tolerance_pct"),
        ("price_tolerance_pct: 1.5", "price_tolerance_pct: lots", "price_tolerance_pct"),
        ("manager_threshold: 5000", "manager_threshold: 0", "manager_threshold"),
        ("enabled: [po, totals]", "enabled: [po, vibes]", "enabled"),
        ("enabled: [po, totals]", "enabled: [po, po]", "twice"),
        ("adapter: mock_api", "adapter: carrier_pigeon", "erp"),
        ("tenant_id: acme", "tenant_id: Acme Clinic!", "tenant_id"),
        ("name: Acme Clinic\n", "", "name"),
        ("erp: {adapter: mock_api}", "erp: {adapter: mock_api, surprise: 1}", "surprise"),
    ],
)
def test_bad_configuration_fails_loudly_and_names_the_problem(
    find: str, replace: str, message: str
) -> None:
    with pytest.raises(TenantConfigError) as error:
        parse_tenant(VALID.replace(find, replace), "acme.yaml")
    assert message in str(error.value) and "acme.yaml" in str(error.value)


def test_not_yaml_and_not_a_mapping_are_refused() -> None:
    for text in ("a: [unclosed", "- just\n- a list\n", ""):
        with pytest.raises(TenantConfigError):
            parse_tenant(text)


def test_safety_cannot_be_switched_off_by_configuration() -> None:
    with pytest.raises(TenantConfigError):
        parse_tenant(VALID.replace("[po, totals]", "[po, suspicious_content]"))


def test_missing_file_and_wrong_id_and_odd_ids(tmp_path: Path) -> None:
    with pytest.raises(TenantConfigError, match="no configuration"):
        load_tenant("ghost", tmp_path)
    (tmp_path / "other.yaml").write_text(VALID, encoding="utf-8")
    with pytest.raises(TenantConfigError, match="named"):
        load_tenant("other", tmp_path)  # file says tenant_id: acme
    with pytest.raises(TenantConfigError, match="invalid tenant id"):
        load_tenant("../piedmont", tmp_path)
