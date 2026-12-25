"""Beginner-friendly educational explanation cards."""

from __future__ import annotations

import streamlit as st


def render_explanation_card(
    what_happened: str,
    why: str,
    observe: str,
    math_details: str | None = None,
) -> None:
    """Render the 3-part educational insight card with optional math expander."""
    st.markdown(
        f"""
        <div class="q-card-accent">
            <div style="margin-bottom: 0.45rem;">
                <span style="color:#38bdf8; font-weight:700;">What happened?</span><br>
                <span style="color:#e2e8f0; font-size:0.93rem;">{what_happened}</span>
            </div>
            <div style="margin-bottom: 0.45rem;">
                <span style="color:#a78bfa; font-weight:700;">Why did it happen?</span><br>
                <span style="color:#e2e8f0; font-size:0.93rem;">{why}</span>
            </div>
            <div>
                <span style="color:#34d399; font-weight:700;">What should I observe?</span><br>
                <span style="color:#e2e8f0; font-size:0.93rem;">{observe}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if math_details:
        with st.expander("Mathematical Details (Advanced)"):
            st.markdown(math_details)
