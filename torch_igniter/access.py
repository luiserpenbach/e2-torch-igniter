"""Shared-password gate for the deployed app.

Set the APP_PASSWORD environment variable (a Fly secret in the deployment) and every
visitor is asked for it once per browser session. Without APP_PASSWORD the app is open,
which is what you want when you run it locally with `streamlit run app.py`.
"""
from __future__ import annotations

import hmac
import os

import streamlit as st


def require_password() -> None:
    expected = os.environ.get("APP_PASSWORD", "")
    if not expected or st.session_state.get("access_ok"):
        return

    st.markdown("## Torch igniter")
    with st.form("access"):
        given = st.text_input("Team password", type="password")
        ok = st.form_submit_button("Open")
    if ok:
        if hmac.compare_digest(given.encode(), expected.encode()):
            st.session_state["access_ok"] = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()
