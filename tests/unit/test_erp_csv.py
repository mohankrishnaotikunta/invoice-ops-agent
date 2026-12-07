import csv
from decimal import Decimal
from pathlib import Path

import pytest

from app.erp import ErpRejected, ErpUnavailable
from app.erp_csv import CsvErpAdapter
from app.tenants import CsvErp, load_tenant
from data.seed_lowcountry import write_erp_exports

TENANT = load_tenant("lowcountry")
assert isinstance(TENANT.erp, CsvErp)


@pytest.fixture
def adapter(tmp_path: Path) -> CsvErpAdapter:
    write_erp_exports(tmp_path / "erp")
    config = TENANT.erp.model_copy(update={"directory": str(tmp_path / "erp")})  # type: ignore[union-attr]
    return CsvErpAdapter(config, tmp_path, {"LC01": 101, "LC02": 102, "LC03": 103})


def test_a_purchase_order_is_read_with_the_clients_column_names(adapter: CsvErpAdapter) -> None:
    po = adapter.get_purchase_order("lc-po-1001")  # case-insensitive
    assert po is not None
    assert (po.po_number, po.vendor_id, po.status, po.currency) == (
        "LC-PO-1001",
        101,
        "open",
        "USD",
    )
    assert [(ln.sku, ln.quantity, ln.unit_price) for ln in po.lines] == [
        ("DEN-GLV-M", 200, Decimal("9.40")),
        ("DEN-BIB-500", 40, Decimal("28.00")),
    ]


def test_an_unknown_po_is_none_not_an_error(adapter: CsvErpAdapter) -> None:
    assert adapter.get_purchase_order("LC-PO-9999") is None


def test_received_quantities_are_totalled_by_sku(adapter: CsvErpAdapter) -> None:
    assert adapter.get_received_quantities("LC-PO-1005") == {"ort-ela-100": 250}
    assert adapter.get_received_quantities("LC-PO-9999") == {}


def test_vendor_bank_and_phone(adapter: CsvErpAdapter) -> None:
    vendor = adapter.get_vendor(101)
    assert vendor is not None and vendor.bank_last4 == "4417" and vendor.phone == "(843) 555-0142"
    assert adapter.get_vendor(999) is None


def test_the_same_idempotency_key_pays_once(adapter: CsvErpAdapter, tmp_path: Path) -> None:
    first = adapter.post_payment("invoice-7", 7, 101, Decimal("100.00"), "USD")
    again = adapter.post_payment("invoice-7", 7, 101, Decimal("100.00"), "USD")
    assert (first.replayed, again.replayed, first.payment_ref) == (False, True, again.payment_ref)
    with (tmp_path / "erp" / "payments_out.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 1
    other = adapter.post_payment("invoice-8", 8, 101, Decimal("5.00"), "USD")
    assert other.payment_ref != first.payment_ref


def test_a_key_reused_for_a_different_payment_is_refused(adapter: CsvErpAdapter) -> None:
    adapter.post_payment("invoice-7", 7, 101, Decimal("100.00"), "USD")
    with pytest.raises(ErpRejected):
        adapter.post_payment("invoice-7", 7, 101, Decimal("999.00"), "USD")


def test_a_missing_export_means_the_erp_is_unavailable(tmp_path: Path) -> None:
    config = TENANT.erp.model_copy(update={"directory": str(tmp_path / "nothing")})  # type: ignore[union-attr]
    with pytest.raises(ErpUnavailable):
        CsvErpAdapter(config, tmp_path, {"LC01": 1}).get_purchase_order("X")


def test_a_renamed_column_is_reported_not_guessed(adapter: CsvErpAdapter, tmp_path: Path) -> None:
    path = tmp_path / "erp" / "receipts.csv"
    path.write_text(
        path.read_text(encoding="utf-8").replace("QTY_RECEIVED", "QTY"), encoding="utf-8"
    )
    with pytest.raises(ErpUnavailable, match="QTY_RECEIVED"):
        adapter.get_received_quantities("LC-PO-1005")
