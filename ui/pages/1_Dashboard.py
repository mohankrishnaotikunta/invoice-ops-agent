"""Dashboard: counts by status, exception types, processing time, cost per invoice."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # so `ui.*` imports work

from ui.api import ApiError
from ui.common import client_from_sidebar

st.set_page_config(page_title="InvoiceOps dashboard", layout="wide")
api = client_from_sidebar()
st.title("Dashboard")

try:
    data = api.dashboard()
except ApiError as exc:
    st.error(f"Could not load the dashboard: {exc}")
    st.stop()

seconds = data["avg_processing_seconds"]
cost = data["cost_per_invoice_usd"]
a, b, c, d = st.columns(4)
a.metric("Invoices", data["invoices"])
b.metric("Average processing time", "n/a" if seconds is None else f"{seconds:.1f} s")
c.metric("Cost per invoice", "n/a" if cost is None else f"${float(cost):.4f}")
d.metric("Paid so far", f"${float(data['paid_total']):,.2f}")

left, right = st.columns(2)
with left:
    st.subheader("Invoices by status")
    if data["by_status"]:
        st.bar_chart(data["by_status"])
with right:
    st.subheader("Exceptions by type")
    if data["exception_types"]:
        st.bar_chart(data["exception_types"])
    else:
        st.caption("No exceptions yet.")
