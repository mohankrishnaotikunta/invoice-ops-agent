"""The sidebar shared by every page: which client, who is acting, and in what role."""

import streamlit as st

from ui.api import ApiClient

TENANTS = ("piedmont", "lowcountry")
ROLES = ("clerk", "manager")


def client_from_sidebar() -> ApiClient:
    st.sidebar.header("Session")
    tenant = st.sidebar.selectbox("Client", TENANTS)
    user = st.sidebar.text_input("Your name", value="pat").strip()
    role = st.sidebar.selectbox("Role", ROLES)
    st.sidebar.caption(
        "The role is sent to the API, which enforces who may approve what. "
        "Choosing 'manager' here is not a login; a real deployment would use one."
    )
    if not user:
        st.sidebar.error("Enter your name: approvals are recorded against it.")
        st.stop()
    return ApiClient(tenant, user, role)
