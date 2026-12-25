"""Quantum statevector evolution, probability analysis, and smooth Bloch trajectories."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from quantum.bloch_math import statevector_to_bloch, statevector_to_spherical
from quantum.circuit_builder import (
    GATE_DEFINITIONS,
    GateSpec,
    append_gate,
    build_initial_state_circuit,
)


@dataclass(frozen=True)
class StateStep:
    """Snapshot of a single-qubit state after a gate execution step."""

    step: int
    gate_label: str
    gate_name: str
    statevector: Statevector
    alpha: complex
    beta: complex
    theta: float
    phi: float
    bloch_xyz: tuple[float, float, float]
    prob_0: float
    prob_1: float
    norm: float
    what_happened: str
    why: str
    observe: str


def compute_probabilities(sv: Statevector) -> tuple[float, float]:
    """Return (P(0), P(1)) computed from Qiskit Statevector amplitudes."""
    probs = sv.probabilities()
    return (float(probs[0]), float(probs[1]))


def analyze_state(
    sv: Statevector,
    step: int = 0,
    gate_label: str = "Initial",
    gate_name: str = "INIT",
    what_happened: str = "Prepared the initial qubit state.",
    why: str = "Every quantum circuit starts from a well-defined initial state.",
    observe: str = "Inspect the starting position on the Bloch sphere and the initial probabilities.",
) -> StateStep:
    """Analyze a Qiskit Statevector and return an immutable StateStep."""
    sv_copy = Statevector(np.array(sv.data, dtype=complex, copy=True))
    alpha = complex(sv_copy.data[0])
    beta = complex(sv_copy.data[1])
    norm = float(np.linalg.norm(sv_copy.data))
    bloch_xyz = statevector_to_bloch(sv_copy)
    theta, phi = statevector_to_spherical(sv_copy)
    prob_0, prob_1 = compute_probabilities(sv_copy)

    return StateStep(
        step=step,
        gate_label=gate_label,
        gate_name=gate_name,
        statevector=sv_copy,
        alpha=alpha,
        beta=beta,
        theta=theta,
        phi=phi,
        bloch_xyz=bloch_xyz,
        prob_0=prob_0,
        prob_1=prob_1,
        norm=norm,
        what_happened=what_happened,
        why=why,
        observe=observe,
    )


def execute_sequence(gates: list[GateSpec], initial_state: str = "|0⟩") -> list[StateStep]:
    """Execute a sequence of single-qubit gates step-by-step using Qiskit Statevector.

    Returns a list of StateStep objects starting at step 0 (the initial state).
    """
    init_qc = build_initial_state_circuit(initial_state)
    current_sv = Statevector.from_instruction(init_qc)

    history: list[StateStep] = [
        analyze_state(
            current_sv,
            step=0,
            gate_label=f"Init ({initial_state})",
            gate_name="INIT",
            what_happened=f"Initialized the qubit in state {initial_state}.",
            why="Quantum circuits evolve a known starting state through unitary gate operations.",
            observe="The Bloch vector starts at the reference point for this state.",
        )
    ]

    for idx, gate in enumerate(gates, start=1):
        step_qc = QuantumCircuit(1)
        append_gate(step_qc, gate)
        current_sv = current_sv.evolve(step_qc)

        meta = GATE_DEFINITIONS[gate.name]
        history.append(
            analyze_state(
                current_sv,
                step=idx,
                gate_label=gate.label,
                gate_name=gate.name,
                what_happened=meta["what_happens"],
                why=meta["why"],
                observe=meta["observe"],
            )
        )

    return history


def _fractional_gate_circuit(gate: GateSpec, fraction: float) -> QuantumCircuit:
    """Build a Qiskit QuantumCircuit representing a fraction t in [0, 1] of a gate's rotation."""
    qc = QuantumCircuit(1)
    n = gate.name
    p = gate.params
    t = max(0.0, min(1.0, float(fraction)))

    if n == "X":
        qc.rx(t * math.pi, 0)
    elif n == "Y":
        qc.ry(t * math.pi, 0)
    elif n == "Z":
        qc.rz(t * math.pi, 0)
    elif n == "S":
        qc.rz(t * (math.pi / 2.0), 0)
    elif n == "T":
        qc.rz(t * (math.pi / 4.0), 0)
    elif n == "H":
        # H is a 180-degree rotation about the (X + Z)/sqrt(2) axis:
        # Ry(-pi/4) -> Rz(t * pi) -> Ry(pi/4) smoothly rotates around (X+Z)/sqrt(2)
        qc.ry(-math.pi / 4.0, 0)
        qc.rz(t * math.pi, 0)
        qc.ry(math.pi / 4.0, 0)
    elif n == "Rx":
        qc.rx(t * p[0], 0)
    elif n == "Ry":
        qc.ry(t * p[0], 0)
    elif n == "Rz":
        qc.rz(t * p[0], 0)
    elif n == "U":
        qc.u(t * p[0], t * p[1], t * p[2], 0)
    return qc


def compute_smooth_trajectory(
    prev_sv: Statevector,
    gate: GateSpec,
    num_points: int = 24,
) -> list[tuple[float, float, float]]:
    """Compute intermediate Bloch sphere coordinates along a gate's rotation arc using Qiskit."""
    if num_points < 2:
        num_points = 2
    points: list[tuple[float, float, float]] = []
    for i in range(num_points + 1):
        t = i / num_points
        frac_qc = _fractional_gate_circuit(gate, t)
        inter_sv = prev_sv.evolve(frac_qc)
        points.append(statevector_to_bloch(inter_sv))
    return points
