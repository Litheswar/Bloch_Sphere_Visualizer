"""Interactive Bloch Sphere & Single-Qubit Gate Visualizer — Main Streamlit Application."""

from __future__ import annotations

import math

import numpy as np
import streamlit as st
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from components.educational_cards import render_explanation_card
from components.gate_controls import render_gate_selector, render_sequence_badges
from components.sidebar import inject_custom_css, render_header, render_sidebar
from components.state_panel import render_state_metrics, render_transition_table
from quantum.bloch_math import (
    REFERENCE_STATES,
    format_complex,
    format_statevector_ket,
)
from quantum.circuit_builder import (
    EXAMPLE_SEQUENCES,
    GATE_DEFINITIONS,
    GateSpec,
    build_circuit,
    get_gate_matrix,
)
from quantum.gate_comparator import COMPARISON_PRESETS, compare_circuits
from quantum.state_analyzer import analyze_state, execute_sequence
from quantum.transpiler import DEFAULT_BASIS_GATES, transpile_to_basis
from visualization.bloch_renderer import create_bloch_figure
from visualization.charts import (
    create_amplitude_chart,
    create_comparison_probability_chart,
    create_phase_wheel_chart,
    create_probability_chart,
)
from visualization.trajectory_renderer import build_trajectory_points

st.set_page_config(
    page_title="Bloch Sphere & Single-Qubit Gate Visualizer",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    if "pg_initial_state" not in st.session_state:
        st.session_state.pg_initial_state = "|0⟩"
    if "pg_gates" not in st.session_state:
        st.session_state.pg_gates = [GateSpec("H"), GateSpec("T"), GateSpec("H")]
    if "pg_active_step" not in st.session_state:
        st.session_state.pg_active_step = len(st.session_state.pg_gates)
    if "cmp_gates_a" not in st.session_state:
        st.session_state.cmp_gates_a = list(COMPARISON_PRESETS["H → Z → H vs X"]["gates_a"])
    if "cmp_gates_b" not in st.session_state:
        st.session_state.cmp_gates_b = list(COMPARISON_PRESETS["H → Z → H vs X"]["gates_b"])
    if "hw_gates" not in st.session_state:
        st.session_state.hw_gates = [GateSpec("H"), GateSpec("T"), GateSpec("H")]


def _format_matrix_latex(mat: np.ndarray) -> str:
    entries = []
    for r in range(2):
        row_strs = [format_complex(complex(mat[r, c]), precision=3).replace(" ", "") for c in range(2)]
        entries.append(" & ".join(row_strs))
    return r"\begin{pmatrix} " + r" \\ ".join(entries) + r" \end{pmatrix}"


# ---------------------------------------------------------------------------
# Page 1: Quantum Playground
# ---------------------------------------------------------------------------
def page_quantum_playground(angle_unit: str) -> None:
    render_header(
        "Quantum Playground",
        "Build custom single-qubit gate sequences, step through Qiskit statevector evolution, and watch the qubit travel across the 3D Bloch sphere.",
    )

    gates: list[GateSpec] = st.session_state.pg_gates
    history = execute_sequence(gates, initial_state=st.session_state.pg_initial_state)

    # Clamp active step safely
    max_step = len(history) - 1
    st.session_state.pg_active_step = max(0, min(st.session_state.pg_active_step, max_step))
    active_step = st.session_state.pg_active_step
    current = history[active_step]

    left_col, right_col = st.columns([1.05, 1.45], gap="large")

    with left_col:
        st.subheader("Circuit Controls")

        # Initial state & example loader
        c_init, c_ex = st.columns(2)
        with c_init:
            state_labels = list(REFERENCE_STATES.keys())
            chosen_init = st.selectbox(
                "Starting State",
                state_labels,
                index=state_labels.index(st.session_state.pg_initial_state),
                key="pg_init_select",
            )
            if chosen_init != st.session_state.pg_initial_state:
                st.session_state.pg_initial_state = chosen_init
                st.rerun()

        with c_ex:
            ex_names = ["— Select Example —"] + list(EXAMPLE_SEQUENCES.keys())
            chosen_ex = st.selectbox("Load Example", ex_names, key="pg_ex_select")
            if chosen_ex != "— Select Example —":
                if st.button("Load Selected Example", width="stretch", key="pg_load_ex_btn"):
                    st.session_state.pg_gates = list(EXAMPLE_SEQUENCES[chosen_ex])
                    st.session_state.pg_initial_state = "|0⟩"
                    st.session_state.pg_active_step = len(st.session_state.pg_gates)
                    st.rerun()

        st.markdown("---")
        new_gate = render_gate_selector(angle_unit=angle_unit, key_prefix="pg")
        if new_gate is not None:
            st.session_state.pg_gates.append(new_gate)
            st.session_state.pg_active_step = len(st.session_state.pg_gates)
            st.rerun()

        st.markdown("---")
        st.markdown("**Gate Sequence**")
        render_sequence_badges(gates, active_step)

        # Sequence editing buttons
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Remove Last Gate", width="stretch", disabled=len(gates) == 0):
                st.session_state.pg_gates.pop()
                st.session_state.pg_active_step = min(active_step, len(st.session_state.pg_gates))
                st.rerun()
        with b2:
            if st.button("Clear Sequence", width="stretch", disabled=len(gates) == 0):
                st.session_state.pg_gates = []
                st.session_state.pg_active_step = 0
                st.rerun()

        st.markdown("**Execution & Step Controls**")
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            if st.button("⏮ Reset", width="stretch", disabled=active_step == 0):
                st.session_state.pg_active_step = 0
                st.rerun()
        with e2:
            if st.button("◀ Prev", width="stretch", disabled=active_step == 0):
                st.session_state.pg_active_step = max(0, active_step - 1)
                st.rerun()
        with e3:
            if st.button("Next ▶", width="stretch", disabled=active_step >= max_step):
                st.session_state.pg_active_step = min(max_step, active_step + 1)
                st.rerun()
        with e4:
            if st.button("Run All ⏭", width="stretch", disabled=active_step >= max_step):
                st.session_state.pg_active_step = max_step
                st.rerun()

        st.markdown("---")
        math_info = (
            f"**Qiskit Circuit (up to Step {active_step}):**\n```\n"
            + str(build_circuit(gates[:active_step], st.session_state.pg_initial_state).draw(output="text"))
            + "\n```\n"
            + f"**Statevector:** `[{format_complex(current.alpha, 4)}, {format_complex(current.beta, 4)}]`"
        )
        render_explanation_card(current.what_happened, current.why, current.observe, math_details=math_info)

    with right_col:
        traj = build_trajectory_points(history, gates, active_step, points_per_gate=24)
        bloch_fig = create_bloch_figure(
            current_step=current,
            history=history[: active_step + 1],
            trajectory_xyz=traj,
            primary_name="Qubit State",
            height=540,
        )
        st.plotly_chart(bloch_fig, width="stretch")

        render_state_metrics(current)

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(create_probability_chart(current.prob_0, current.prob_1), width="stretch")
        with ch2:
            st.plotly_chart(create_amplitude_chart(current.alpha, current.beta), width="stretch")

    st.subheader("Step-by-Step State Transition Table")
    render_transition_table(history, active_step)


# ---------------------------------------------------------------------------
# Page 2: Bloch Sphere Explorer
# ---------------------------------------------------------------------------
def page_bloch_explorer() -> None:
    render_header(
        "Bloch Sphere Explorer",
        "Inspect the six landmark single-qubit states on the Bloch sphere and understand their geometry, amplitudes, and measurement probabilities.",
    )

    state_keys = list(REFERENCE_STATES.keys())
    selected_label = st.radio("Choose a Landmark State", state_keys, horizontal=True)
    info = REFERENCE_STATES[selected_label]

    sv = Statevector(info["amplitudes"])
    step = analyze_state(
        sv,
        step=0,
        gate_label=selected_label,
        gate_name="REF",
        what_happened=info["description"],
        why=info["geometry"],
        observe="Compare the vector's direction on the 3D sphere with the measurement probabilities below.",
    )

    c1, c2 = st.columns([1.3, 1.0], gap="large")
    with c1:
        fig = create_bloch_figure(step, primary_name=f"State {selected_label}", height=520)
        st.plotly_chart(fig, width="stretch")

    with c2:
        st.subheader(info["name"])
        render_state_metrics(step)
        st.plotly_chart(create_probability_chart(step.prob_0, step.prob_1), width="stretch")
        render_explanation_card(
            info["description"],
            info["geometry"],
            "Notice how states on the equator (|+⟩, |−⟩, |+i⟩, |−i⟩) all have 50% / 50% Z-basis probabilities, differing only in relative phase.",
        )


# ---------------------------------------------------------------------------
# Page 3: Gate Explorer
# ---------------------------------------------------------------------------
def page_gate_explorer(angle_unit: str) -> None:
    render_header(
        "Gate Explorer",
        "Explore each single-qubit gate individually: inspect its unitary matrix, Bloch rotation axis, and before-and-after quantum state.",
    )

    c_ctrl, c_viz = st.columns([1.0, 1.35], gap="large")

    with c_ctrl:
        gate_name = st.selectbox(
            "Select Gate to Explore",
            list(GATE_DEFINITIONS.keys()),
            format_func=lambda g: f"{g} — {GATE_DEFINITIONS[g]['name']}",
        )
        meta = GATE_DEFINITIONS[gate_name]
        init_state = st.selectbox("Test Input State", list(REFERENCE_STATES.keys()), index=0)

        params_rad: list[float] = []
        if meta["param_names"]:
            st.markdown("**Gate Angle Parameters**")
            for pname, def_rad in zip(meta["param_names"], meta["default_params"]):
                if angle_unit == "Degrees":
                    deg = st.slider(
                        f"{pname} (degrees)",
                        min_value=-360.0,
                        max_value=360.0,
                        value=float(round(math.degrees(def_rad), 1)),
                        step=5.0,
                        key=f"ge_{gate_name}_{pname}_deg",
                    )
                    params_rad.append(math.radians(deg))
                else:
                    rad = st.slider(
                        f"{pname} (radians)",
                        min_value=-2.0 * math.pi,
                        max_value=2.0 * math.pi,
                        value=float(def_rad),
                        step=0.05,
                        key=f"ge_{gate_name}_{pname}_rad",
                    )
                    params_rad.append(float(rad))

        gate_spec = GateSpec(gate_name, tuple(params_rad))
        mat = get_gate_matrix(gate_spec)

        st.markdown("**Unitary Matrix (from Qiskit Operator)**")
        st.latex(rf"{gate_spec.name} = {_format_matrix_latex(mat)}")

        st.markdown(f"**Bloch Action:** {meta['bloch_action']}")
        render_explanation_card(meta["what_happens"], meta["why"], meta["observe"])

    with c_viz:
        history = execute_sequence([gate_spec], initial_state=init_state)
        before_step, after_step = history[0], history[1]
        traj = build_trajectory_points(history, [gate_spec], active_step=1, points_per_gate=28)

        fig = create_bloch_figure(
            current_step=after_step,
            history=history,
            trajectory_xyz=traj,
            primary_name=f"After {gate_spec.label}",
            height=500,
        )
        st.plotly_chart(fig, width="stretch")

        b_col, a_col = st.columns(2)
        with b_col:
            st.markdown("**Before Gate**")
            st.code(
                f"|ψ_in⟩ = {format_statevector_ket(before_step.statevector, 3)}\n"
                f"Bloch: ({before_step.bloch_xyz[0]:+.3f}, {before_step.bloch_xyz[1]:+.3f}, {before_step.bloch_xyz[2]:+.3f})\n"
                f"P(0) = {before_step.prob_0*100:.1f}%, P(1) = {before_step.prob_1*100:.1f}%"
            )
        with a_col:
            st.markdown("**After Gate**")
            st.code(
                f"|ψ_out⟩ = {format_statevector_ket(after_step.statevector, 3)}\n"
                f"Bloch: ({after_step.bloch_xyz[0]:+.3f}, {after_step.bloch_xyz[1]:+.3f}, {after_step.bloch_xyz[2]:+.3f})\n"
                f"P(0) = {after_step.prob_0*100:.1f}%, P(1) = {after_step.prob_1*100:.1f}%"
            )

        st.plotly_chart(
            create_comparison_probability_chart(
                (before_step.prob_0, before_step.prob_1),
                (after_step.prob_0, after_step.prob_1),
                label_a="Before",
                label_b="After",
            ),
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Page 4: Phase Explorer
# ---------------------------------------------------------------------------
def page_phase_explorer() -> None:
    render_header(
        "Phase Explorer",
        "Discover why global phase is physically unobservable while relative phase rotates the Bloch vector and drives quantum interference.",
    )

    tab_global, tab_relative = st.tabs(["Global Phase e^(iγ)|ψ⟩", "Relative Phase & Hadamard Interference"])

    with tab_global:
        c1, c2 = st.columns([1.0, 1.3], gap="large")
        with c1:
            gamma_deg = st.slider("Global Phase γ (degrees)", 0.0, 360.0, 60.0, step=5.0, key="gp_slider")
            gamma_rad = math.radians(gamma_deg)

            base_sv = Statevector([1.0 / math.sqrt(2), 1.0j / math.sqrt(2)])
            shifted_sv = Statevector(np.exp(1j * gamma_rad) * base_sv.data)

            step_base = analyze_state(base_sv, step=0, gate_label="|ψ⟩")
            step_shifted = analyze_state(shifted_sv, step=1, gate_label="e^(iγ)|ψ⟩")

            st.latex(rf"|\psi'\rangle = e^{{i \cdot {gamma_deg:.0f}^\circ}} |\psi\rangle")
            st.code(
                f"Original |ψ⟩:  [{format_complex(step_base.alpha, 3)}, {format_complex(step_base.beta, 3)}]\n"
                f"Shifted |ψ'⟩:  [{format_complex(step_shifted.alpha, 3)}, {format_complex(step_shifted.beta, 3)}]\n"
                f"Bloch |ψ⟩:     ({step_base.bloch_xyz[0]:+.3f}, {step_base.bloch_xyz[1]:+.3f}, {step_base.bloch_xyz[2]:+.3f})\n"
                f"Bloch |ψ'⟩:    ({step_shifted.bloch_xyz[0]:+.3f}, {step_shifted.bloch_xyz[1]:+.3f}, {step_shifted.bloch_xyz[2]:+.3f})\n"
                f"P(0) = {step_shifted.prob_0*100:.1f}%, P(1) = {step_shifted.prob_1*100:.1f}%"
            )
            st.plotly_chart(create_phase_wheel_chart(gamma_rad, title=f"Global Phase Factor e^(i·{gamma_deg:.0f}°)"), width="stretch")
            render_explanation_card(
                "Multiplying the entire state by e^(iγ) rotates both α and β together in the complex plane.",
                "Measurement probabilities depend on |α|² and |β|², and Bloch coordinates depend on α*β — the common factor e^(-iγ)e^(iγ) = 1 cancels out.",
                "Move the slider to any angle: the Bloch vector stays completely stationary.",
            )

        with c2:
            fig = create_bloch_figure(step_shifted, secondary_step=step_base, primary_name="e^(iγ)|ψ⟩", secondary_name="|ψ⟩", height=530)
            st.plotly_chart(fig, width="stretch")

    with tab_relative:
        c1, c2 = st.columns([1.0, 1.3], gap="large")
        with c1:
            phi_deg = st.slider("Relative Phase φ (degrees)", 0.0, 360.0, 90.0, step=5.0, key="rp_slider")
            phi_rad = math.radians(phi_deg)
            apply_h = st.checkbox("Apply Hadamard (H) after phase rotation to reveal phase in Z-measurement", value=True)

            qc = QuantumCircuit(1)
            qc.h(0)
            qc.rz(phi_rad, 0)
            sv_before_h = Statevector.from_instruction(qc)
            step_before_h = analyze_state(sv_before_h, step=1, gate_label=f"Rz({phi_deg:.0f}°)|+⟩")

            if apply_h:
                qc_after = qc.copy()
                qc_after.h(0)
                sv_after_h = Statevector.from_instruction(qc_after)
                step_after_h = analyze_state(sv_after_h, step=2, gate_label="After H")
            else:
                step_after_h = step_before_h

            st.latex(rf"|\psi(\phi)\rangle = \frac{{|0\rangle + e^{{i\phi}}|1\rangle}}{{\sqrt{{2}}}}, \quad \phi = {phi_deg:.0f}^\circ")
            render_state_metrics(step_after_h)
            st.plotly_chart(create_probability_chart(step_after_h.prob_0, step_after_h.prob_1), width="stretch")
            render_explanation_card(
                "Changing φ rotates the relative phase of |1⟩ relative to |0⟩.",
                "Before Hadamard, the state moves around the equator so P(0)=P(1)=50%. Applying H maps the X-axis onto the Z-axis, turning phase differences into measurable probability differences!",
                "With H enabled, sweep φ from 0° to 180° and watch P(0) smoothly shift from 100% to 0%.",
            )

        with c2:
            if apply_h:
                fig = create_bloch_figure(
                    step_after_h,
                    secondary_step=step_before_h,
                    primary_name="After H (Interference)",
                    secondary_name="Before H (Equator)",
                    height=540,
                )
            else:
                fig = create_bloch_figure(step_before_h, primary_name="Relative Phase State", height=540)
            st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Page 5: Circuit Comparison Lab
# ---------------------------------------------------------------------------
def page_circuit_comparison(angle_unit: str) -> None:
    render_header(
        "Circuit Comparison Lab",
        "Compare two single-qubit circuits side-by-side, inspect state fidelity, and distinguish exact equality from global-phase equivalence.",
    )

    preset_names = ["Custom"] + list(COMPARISON_PRESETS.keys())
    chosen_preset = st.selectbox("Load Identity Verification Preset", preset_names)
    if chosen_preset != "Custom":
        preset = COMPARISON_PRESETS[chosen_preset]
        st.caption(str(preset["description"]))
        if st.button("Load Preset into A & B", type="primary"):
            st.session_state.cmp_gates_a = list(preset["gates_a"])
            st.session_state.cmp_gates_b = list(preset["gates_b"])
            st.rerun()

    init_state = st.selectbox("Initial State for Comparison", list(REFERENCE_STATES.keys()), index=0, key="cmp_init")

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.subheader("Circuit A")
        add_a = render_gate_selector(angle_unit=angle_unit, key_prefix="cmp_a")
        if add_a is not None:
            st.session_state.cmp_gates_a.append(add_a)
            st.rerun()
        render_sequence_badges(st.session_state.cmp_gates_a, len(st.session_state.cmp_gates_a))
        ca1, ca2 = st.columns(2)
        if ca1.button("Remove Last (A)", width="stretch", disabled=len(st.session_state.cmp_gates_a) == 0):
            st.session_state.cmp_gates_a.pop()
            st.rerun()
        if ca2.button("Clear (A)", width="stretch", disabled=len(st.session_state.cmp_gates_a) == 0):
            st.session_state.cmp_gates_a = []
            st.rerun()

    with col_b:
        st.subheader("Circuit B")
        add_b = render_gate_selector(angle_unit=angle_unit, key_prefix="cmp_b")
        if add_b is not None:
            st.session_state.cmp_gates_b.append(add_b)
            st.rerun()
        render_sequence_badges(st.session_state.cmp_gates_b, len(st.session_state.cmp_gates_b))
        cb1, cb2 = st.columns(2)
        if cb1.button("Remove Last (B)", width="stretch", disabled=len(st.session_state.cmp_gates_b) == 0):
            st.session_state.cmp_gates_b.pop()
            st.rerun()
        if cb2.button("Clear (B)", width="stretch", disabled=len(st.session_state.cmp_gates_b) == 0):
            st.session_state.cmp_gates_b = []
            st.rerun()

    res = compare_circuits(st.session_state.cmp_gates_a, st.session_state.cmp_gates_b, initial_state=init_state)

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("State Fidelity", f"{res.fidelity:.6f}")
    m2.metric("Bloch Distance", f"{res.bloch_dist:.6f}")
    m3.metric("Exact SV Equal", "Yes" if res.exact_sv_equal else "No")
    m4.metric("Up to Global Phase", "Yes" if res.global_phase_sv_equal else "No")
    m5.metric("Operator Equiv", "Yes" if res.operator_equiv else "No")

    if res.operator_equiv and not res.exact_sv_equal and res.global_phase_diff is not None:
        st.info(
            f"Circuits A and B are **physically equivalent up to a global phase** of "
            f"`{math.degrees(res.global_phase_diff):.2f}°` (`{res.global_phase_diff:.4f} rad`). "
            "They produce identical Bloch vectors and measurement probabilities."
        )
    elif res.operator_equiv:
        st.success("Circuits A and B are **mathematically and physically equivalent**!")
    else:
        st.warning("Circuits A and B represent **different** quantum operations.")

    viz_l, viz_r = st.columns([1.2, 1.0], gap="large")
    with viz_l:
        step_a = analyze_state(res.sv_a, step=1, gate_label="Circuit A")
        step_b = analyze_state(res.sv_b, step=1, gate_label="Circuit B")
        st.plotly_chart(
            create_bloch_figure(step_a, secondary_step=step_b, primary_name="Circuit A", secondary_name="Circuit B", height=480),
            width="stretch",
        )
    with viz_r:
        st.plotly_chart(create_comparison_probability_chart(res.probs_a, res.probs_b), width="stretch")
        st.markdown("**Circuit A Diagram**")
        st.code(str(res.circuit_a.draw(output="text")))
        st.markdown("**Circuit B Diagram**")
        st.code(str(res.circuit_b.draw(output="text")))


# ---------------------------------------------------------------------------
# Page 6: Hardware Gate Decomposition
# ---------------------------------------------------------------------------
def page_hardware_decomposition(angle_unit: str) -> None:
    render_header(
        "Hardware Gate Decomposition",
        "See how Qiskit's transpiler compiles high-level quantum gates into a hardware-native basis gate set (rz, sx, x).",
    )

    c_left, c_right = st.columns([1.0, 1.3], gap="large")

    with c_left:
        st.subheader("Circuit & Transpiler Settings")
        ex_choice = st.selectbox("Load Circuit Example", ["Custom"] + list(EXAMPLE_SEQUENCES.keys()), key="hw_ex")
        if ex_choice != "Custom" and st.button("Load Example", key="hw_load_ex"):
            st.session_state.hw_gates = list(EXAMPLE_SEQUENCES[ex_choice])
            st.rerun()

        add_hw = render_gate_selector(angle_unit=angle_unit, key_prefix="hw")
        if add_hw is not None:
            st.session_state.hw_gates.append(add_hw)
            st.rerun()

        render_sequence_badges(st.session_state.hw_gates, len(st.session_state.hw_gates))
        h1, h2 = st.columns(2)
        if h1.button("Remove Last", key="hw_rem", width="stretch", disabled=len(st.session_state.hw_gates) == 0):
            st.session_state.hw_gates.pop()
            st.rerun()
        if h2.button("Clear", key="hw_clr", width="stretch", disabled=len(st.session_state.hw_gates) == 0):
            st.session_state.hw_gates = []
            st.rerun()

        opt_level = st.select_slider("Transpiler Optimization Level", options=[0, 1, 2, 3], value=1)

        render_explanation_card(
            "Real quantum processors only implement a small set of native physical pulses (here: rz, sx = √X, and x).",
            "Qiskit's transpiler rewrites any single-qubit unitary into a sequence of rz rotations and √X pulses using Euler decomposition.",
            "Compare gate counts and circuit depth before and after transpilation while verifying that state fidelity remains 1.000000.",
        )

    with c_right:
        res = transpile_to_basis(st.session_state.hw_gates, basis_gates=DEFAULT_BASIS_GATES, optimization_level=opt_level)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Original Gates", res.original_gate_count)
        m2.metric("Transpiled Gates", res.transpiled_gate_count)
        m3.metric("Depth (Orig → Trans)", f"{res.original_depth} → {res.transpiled_depth}")
        m4.metric("State Fidelity", f"{res.fidelity:.6f}")

        if res.operator_equiv:
            st.success("Verified via Qiskit Operator & Statevector: transpiled circuit is physically equivalent to the original circuit (up to global phase).")

        st.markdown("**Original Circuit**")
        st.code(res.original_diagram)

        st.markdown(f"**Transpiled Circuit (Basis: {', '.join(DEFAULT_BASIS_GATES)})**")
        st.code(res.transpiled_diagram)

        st.markdown("**Native Basis Gate Breakdown**")
        st.json(res.basis_gate_counts if res.basis_gate_counts else {"info": "Identity (0 native gates needed)"})
        st.caption("Note: Equivalence and state fidelity are computed with Qiskit's ideal Statevector simulator, not on a physical QPU.")


# ---------------------------------------------------------------------------
# Page 7: Learning Center
# ---------------------------------------------------------------------------
def page_learning_center() -> None:
    render_header(
        "Learning Center",
        "Beginner-friendly visual explanations of the 13 core concepts behind single-qubit quantum computing and the Bloch sphere.",
    )

    topics = [
        ("1. What is a Qubit?", "Unlike a classical bit that is strictly 0 or 1, a qubit can exist in a linear combination (superposition) of both |0⟩ and |1⟩ at the same time.", r"|\psi\rangle = \alpha|0\rangle + \beta|1\rangle, \quad |\alpha|^2 + |\beta|^2 = 1"),
        ("2. What is a Quantum State?", "A quantum state captures everything needed to predict measurement outcomes of a qubit. Pure single-qubit states correspond to points on the surface of the Bloch sphere.", None),
        ("3. What is a Statevector?", "A statevector is a column vector of complex numbers [α, β]ᵀ representing the probability amplitudes of |0⟩ and |1⟩.", r"|\psi\rangle = \begin{pmatrix} \alpha \\ \beta \end{pmatrix}"),
        ("4. What is a Bloch Sphere?", "A 3D unit sphere that maps any pure single-qubit state to a point (x, y, z) on its surface, making abstract complex amplitudes easy to visualize as 3D rotations.", r"x = 2\operatorname{Re}(\alpha^*\beta),\; y = 2\operatorname{Im}(\alpha^*\beta),\; z = |\alpha|^2 - |\beta|^2"),
        ("5. What are Quantum Gates?", "Quantum gates are reversible unitary operations that rotate the qubit's statevector on the Bloch sphere without losing total probability.", r"U^\dagger U = I"),
        ("6. Pauli Gates (X, Y, Z)", "The three fundamental 180° rotations around the X, Y, and Z axes. X flips |0⟩↔|1⟩, Z flips phase |+⟩↔|−⟩, and Y does both.", None),
        ("7. Hadamard Gate (H)", "The bridge between classical basis states and superposition: H maps |0⟩ → |+⟩ and |1⟩ → |−⟩ by rotating 180° around the diagonal (X+Z)/√2 axis.", r"H = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}"),
        ("8. Phase Gates (S and T)", "Z-axis rotations that change the relative phase without changing Z-basis measurement probabilities: S rotates by 90° (π/2) and T rotates by 45° (π/4).", None),
        ("9. Rotation Gates (Rx, Ry, Rz, U)", "Parameterized gates that rotate the Bloch vector by any continuous angle θ around X, Y, or Z — or any arbitrary 3D rotation with U(θ, φ, λ).", None),
        ("10. Measurement Probabilities", "When measured in the computational basis, a qubit collapses to 0 with probability |α|² or to 1 with probability |β|².", r"P(0) = |\alpha|^2, \quad P(1) = |\beta|^2"),
        ("11. Global Phase vs Relative Phase", "Global phase e^(iγ)|ψ⟩ multiplies the whole state and is physically unobservable. Relative phase between |0⟩ and |1⟩ rotates the Bloch vector around the Z-axis and affects interference.", None),
        ("12. Quantum Gate Equivalence", "Two circuits are physically equivalent if their unitaries differ by at most a global phase (e.g., HZH = X, and HTH = e^(iπ/8)Rx(π/4)).", None),
        ("13. Hardware Gate Decomposition", "Physical quantum computers support a small native gate set (such as rz, sx, x). A transpiler decomposes abstract gates like H or T into sequences of native hardware gates.", None),
    ]

    for title, desc, formula in topics:
        with st.expander(title, expanded=(title.startswith("1.") or title.startswith("4."))):
            st.write(desc)
            if formula:
                st.latex(formula)


def main() -> None:
    inject_custom_css()
    _init_session_state()
    page, angle_unit = render_sidebar()

    if page == "Quantum Playground":
        page_quantum_playground(angle_unit)
    elif page == "Bloch Sphere Explorer":
        page_bloch_explorer()
    elif page == "Gate Explorer":
        page_gate_explorer(angle_unit)
    elif page == "Phase Explorer":
        page_phase_explorer()
    elif page == "Circuit Comparison Lab":
        page_circuit_comparison(angle_unit)
    elif page == "Hardware Gate Decomposition":
        page_hardware_decomposition(angle_unit)
    elif page == "Learning Center":
        page_learning_center()


if __name__ == "__main__":
    main()
