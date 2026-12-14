"""Where a visitor came from (reddit, tiktok, x...), kept through Google sign-in and attached to Stripe payment links.

The website adds ?src=<channel> to links into this app. We remember it in session state and in a small first-party
cookie (30 days, no personal data) because signing in with Google reloads the app and loses session state.
Stripe Payment Links accept ?client_reference_id=..., which then shows on the payment in the Stripe dashboard.
"""
from __future__ import annotations

import re
from urllib.parse import quote

import streamlit as st

_KEY, _COOKIE = "gg_src", "gg_src"


def _clean(v) -> str:
    return re.sub(r"[^a-z0-9_-]", "", str(v or "").lower())[:40]


def capture() -> str:
    """Call once near the top of the app. Returns the visitor's source ('' if unknown)."""
    tagged = _clean(st.query_params.get("src", ""))
    if tagged:
        if st.session_state.get(_KEY) != tagged:
            st.session_state[_KEY] = tagged
            import streamlit.components.v1 as components
            # same-origin srcdoc frame: sets the cookie on this app's own domain
            components.html(f"<script>document.cookie='{_COOKIE}={tagged}; path=/; max-age=2592000; SameSite=Lax; Secure';</script>",
                            height=0)
        return tagged
    if not st.session_state.get(_KEY):
        try:
            st.session_state[_KEY] = _clean(st.context.cookies.get(_COOKIE, ""))
        except Exception:
            st.session_state[_KEY] = ""
    return st.session_state.get(_KEY, "")


def pay_link(link: str, email: str = "") -> str:
    """Stripe Payment Link with the customer's email filled in and the source as client_reference_id."""
    if not link:
        return link
    parts = []
    if email:
        parts.append(f"prefilled_email={quote(email)}")
    src = st.session_state.get(_KEY, "")
    if src:
        parts.append(f"client_reference_id=src_{src}")
    return link + ("&" if "?" in link else "?") + "&".join(parts) if parts else link
