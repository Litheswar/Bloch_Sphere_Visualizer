"""Statevector metrics cards and step-by-step state transition table."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from quantum.bloch_math import format_complex, format_statevector_ket
from quantum.state_analyzer import StateStep


def render_state_metrics(step: StateStep) -> None:
    """Render current quantum state metrics in clean rounded cards."""
    bx, by, bz = step.bloch_xyz
    ket_str = format_statevector_ket(step.statevector, precision=3)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="q-card">
                <div class="q-label">Quantum State |ψ⟩ (Step {step.step}: {step.gate_label})</div>
                <div class="q-value">{ket_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="q-card">
                <div class="q-label">Bloch Coordinates (X, Y, Z)</div>
                <div class="q-value">({bx:+.3f}, {by:+.3f}, {bz:+.3f})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("α (|0⟩ amp)", format_complex(step.alpha, 3))
    m2.metric("β (|1⟩ amp)", format_complex(step.beta, 3))
    m3.metric("P(|0⟩)", f"{step.prob_0 * 100:.1f}%")
    m4.metric("P(|1⟩)", f"{step.prob_1 * 100:.1f}%")

    s1, s2, s3 = st.columns(3)
    s1.caption(f"Polar θ = {math.degrees(step.theta):.1f}° ({step.theta:.3f} rad)")
    s2.caption(f"Azimuth φ = {math.degrees(step.phi):.1f}° ({step.phi:.3f} rad)")
    s3.caption(f"Norm ||ψ|| = {step.norm:.6f}")


def render_transition_table(history: list[StateStep], active_step: int) -> None:
    """Render the full state transition table for all computed steps."""
    if not history:
        return

    rows = []
    for s in history:
        bx, by, bz = s.bloch_xyz
        marker = "▶ " if s.step == active_step else ""
        rows.append(
            {
                "Step": f"{marker}{s.step}",
                "Gate": s.gate_label,
                "α": format_complex(s.alpha, 4),
                "β": format_complex(s.beta, 4),
                "θ (°)": f"{math.degrees(s.theta):.1f}°",
                "φ (°)": f"{math.degrees(s.phi):.1f}°",
                "X": f"{bx:+.4f}",
                "Y": f"{by:+.4f}",
                "Z": f"{bz:+.4f}",
                "P(0)": f"{s.prob_0 * 100:.2f}%",
                "P(1)": f"{s.prob_1 * 100:.2f}%",
            }
        )

    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)
