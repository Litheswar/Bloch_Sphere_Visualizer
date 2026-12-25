"""Reusable gate selection and sequence display components."""

from __future__ import annotations

import math

import streamlit as st

from quantum.circuit_builder import GATE_DEFINITIONS, GateSpec

ALL_GATES = list(GATE_DEFINITIONS.keys())


def render_gate_selector(angle_unit: str = "Degrees", key_prefix: str = "gate") -> GateSpec | None:
    """Render gate picker + parameter inputs + Add Gate button. Returns GateSpec on click."""
    selected_gate = st.selectbox(
        "Select Quantum Gate",
        ALL_GATES,
        format_func=lambda g: f"{g} — {GATE_DEFINITIONS[g]['name']}",
        key=f"{key_prefix}_select",
    )

    meta = GATE_DEFINITIONS[selected_gate]
    st.caption(meta["summary"])

    params_rad: list[float] = []
    param_names = meta["param_names"]
    defaults = meta["default_params"]

    if param_names:
        cols = st.columns(len(param_names))
        for idx, (pname, default_rad) in enumerate(zip(param_names, defaults)):
            with cols[idx]:
                if angle_unit == "Degrees":
                    val_deg = st.number_input(
                        f"{pname} (deg)",
                        min_value=-720.0,
                        max_value=720.0,
                        value=float(round(math.degrees(default_rad), 2)),
                        step=15.0,
                        key=f"{key_prefix}_{selected_gate}_{pname}_deg",
                    )
                    params_rad.append(math.radians(float(val_deg)))
                else:
                    val_rad = st.number_input(
                        f"{pname} (rad)",
                        min_value=-4.0 * math.pi,
                        max_value=4.0 * math.pi,
                        value=float(round(default_rad, 4)),
                        step=float(round(math.pi / 12, 4)),
                        format="%.4f",
                        key=f"{key_prefix}_{selected_gate}_{pname}_rad",
                    )
                    params_rad.append(float(val_rad))

    if st.button("Add Gate to Sequence", width="stretch", type="primary", key=f"{key_prefix}_add_btn"):
        try:
            return GateSpec(selected_gate, tuple(params_rad))
        except ValueError as exc:
            st.error(f"Invalid gate parameters: {exc}")
            return None
    return None


def render_sequence_badges(gates: list[GateSpec], active_step: int) -> None:
    """Display the current gate sequence as styled badges."""
    if not gates:
        st.info("Circuit sequence is empty. Add a gate or load an example sequence.")
        return

    badges_html = ['<span class="q-badge q-badge-done">0: Init</span>']
    for idx, gate in enumerate(gates, start=1):
        if idx == active_step:
            cls = "q-badge q-badge-active"
        elif idx < active_step:
            cls = "q-badge q-badge-done"
        else:
            cls = "q-badge"
        badges_html.append(f'<span class="{cls}">{idx}: {gate.label}</span>')

    st.markdown(" ".join(badges_html), unsafe_allow_html=True)
