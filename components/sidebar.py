"""Sidebar navigation, global dark theme styling, and application header."""

from __future__ import annotations

import streamlit as st

PAGES = [
    "Quantum Playground",
    "Bloch Sphere Explorer",
    "Gate Explorer",
    "Phase Explorer",
    "Circuit Comparison Lab",
    "Hardware Gate Decomposition",
    "Learning Center",
]


def inject_custom_css() -> None:
    """Inject restrained Apple-inspired dark scientific UI styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 18% 10%, #111c33 0%, #0b1120 48%, #070b14 100%);
            color: #e2e8f0;
            font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1526 0%, #090e1a 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .q-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
            backdrop-filter: blur(10px);
        }
        .q-card-accent {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.10) 0%, rgba(139, 92, 246, 0.10) 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.85rem;
        }
        .q-hero {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.90) 0%, rgba(30, 41, 59, 0.65) 100%);
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-radius: 16px;
            padding: 1.15rem 1.45rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.40);
        }
        .q-hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #f8fafc 0%, #38bdf8 60%, #a78bfa 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 0.25rem 0;
        }
        .q-hero-sub {
            color: #94a3b8;
            font-size: 0.94rem;
            margin: 0;
        }
        .q-badge {
            display: inline-block;
            padding: 0.28rem 0.68rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            margin: 0.18rem 0.22rem 0.18rem 0;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(30, 41, 59, 0.8);
            color: #cbd5e1;
        }
        .q-badge-done {
            background: rgba(56, 189, 248, 0.16);
            border-color: rgba(56, 189, 248, 0.50);
            color: #7dd3fc;
        }
        .q-badge-active {
            background: rgba(139, 92, 246, 0.22);
            border-color: rgba(167, 139, 250, 0.70);
            color: #ede9fe;
        }
        .q-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 0.2rem;
        }
        .q-value {
            font-size: 1.08rem;
            font-weight: 600;
            color: #f8fafc;
            font-family: "JetBrains Mono", "Fira Code", monospace;
        }
        .stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            transition: all 0.18s ease;
        }
        .stButton > button:hover {
            border-color: #38bdf8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, subtitle: str) -> None:
    """Render a clean, consistent page header."""
    st.markdown(
        f"""
        <div class="q-hero">
            <div class="q-hero-title">{title}</div>
            <p class="q-hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, str]:
    """Render navigation sidebar and return (selected_page, angle_unit)."""
    with st.sidebar:
        st.markdown("### Bloch Sphere Studio")
        st.caption("Single-Qubit Quantum Geometry & Gate Visualizer")
        st.divider()

        if "nav_page" not in st.session_state:
            st.session_state.nav_page = PAGES[0]

        page = st.radio(
            "Navigation",
            PAGES,
            index=PAGES.index(st.session_state.nav_page),
            key="sidebar_nav_radio",
        )
        st.session_state.nav_page = page

        st.divider()
        angle_unit = st.radio(
            "Rotation Angle Unit",
            ["Degrees", "Radians"],
            horizontal=True,
            help="Choose whether rotation angles for Rx, Ry, Rz, and U are entered in degrees or radians.",
        )

        st.divider()
        st.markdown(
            """
            <div class="q-card" style="padding: 0.8rem 0.9rem; font-size: 0.82rem; color: #94a3b8;">
                <b style="color: #e2e8f0;">Simulation Engine</b><br>
                Powered by <b>Qiskit Statevector</b> (ideal noiseless single-qubit simulator).
            </div>
            """,
            unsafe_allow_html=True,
        )

    return page, angle_unit
