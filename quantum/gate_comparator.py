"""Circuit comparison and quantum gate equivalence verification using Qiskit."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector, state_fidelity

from quantum.bloch_math import bloch_distance, statevector_to_bloch
from quantum.circuit_builder import GateSpec, build_circuit
from quantum.state_analyzer import compute_probabilities


@dataclass(frozen=True)
class ComparisonResult:
    """Results of comparing two single-qubit gate sequences."""

    circuit_a: QuantumCircuit
    circuit_b: QuantumCircuit
    sv_a: Statevector
    sv_b: Statevector
    bloch_a: tuple[float, float, float]
    bloch_b: tuple[float, float, float]
    probs_a: tuple[float, float]
    probs_b: tuple[float, float]
    fidelity: float
    bloch_dist: float
    exact_sv_equal: bool
    global_phase_sv_equal: bool
    operator_equiv: bool
    global_phase_diff: float | None


def _extract_global_phase_diff(sv_a: Statevector, sv_b: Statevector, tol: float = 1e-8) -> float | None:
    """Return global phase difference gamma in (-pi, pi] if sv_b == e^(i*gamma) * sv_a, else None."""
    if not sv_a.equiv(sv_b, atol=tol):
        return None
    overlap = complex(np.vdot(sv_a.data, sv_b.data))
    if abs(overlap) < tol:
        return None
    return float(np.angle(overlap))


def compare_circuits(
    gates_a: list[GateSpec],
    gates_b: list[GateSpec],
    initial_state: str = "|0⟩",
    tol: float = 1e-8,
) -> ComparisonResult:
    """Compare two single-qubit circuits on final statevectors, Bloch vectors, fidelity, and operator equivalence."""
    qc_a = build_circuit(gates_a, initial_state=initial_state)
    qc_b = build_circuit(gates_b, initial_state=initial_state)

    sv_a = Statevector.from_instruction(qc_a)
    sv_b = Statevector.from_instruction(qc_b)

    bloch_a = statevector_to_bloch(sv_a)
    bloch_b = statevector_to_bloch(sv_b)

    probs_a = compute_probabilities(sv_a)
    probs_b = compute_probabilities(sv_b)

    fidelity = float(state_fidelity(sv_a, sv_b))
    fidelity = max(0.0, min(1.0, fidelity))
    dist = bloch_distance(bloch_a, bloch_b)

    exact_sv_equal = bool(np.allclose(sv_a.data, sv_b.data, atol=tol, rtol=0.0))
    global_phase_sv_equal = bool(sv_a.equiv(sv_b, atol=tol))

    # Compare the gate sequences as operators (independent of initial state)
    op_qc_a = build_circuit(gates_a, initial_state="|0⟩")
    op_qc_b = build_circuit(gates_b, initial_state="|0⟩")
    operator_equiv = bool(Operator(op_qc_a).equiv(Operator(op_qc_b), atol=tol))

    phase_diff = _extract_global_phase_diff(sv_a, sv_b, tol=tol)

    return ComparisonResult(
        circuit_a=qc_a,
        circuit_b=qc_b,
        sv_a=sv_a,
        sv_b=sv_b,
        bloch_a=bloch_a,
        bloch_b=bloch_b,
        probs_a=probs_a,
        probs_b=probs_b,
        fidelity=fidelity,
        bloch_dist=dist,
        exact_sv_equal=exact_sv_equal,
        global_phase_sv_equal=global_phase_sv_equal,
        operator_equiv=operator_equiv,
        global_phase_diff=phase_diff,
    )


COMPARISON_PRESETS: dict[str, dict[str, object]] = {
    "H → Z → H vs X": {
        "gates_a": [GateSpec("H"), GateSpec("Z"), GateSpec("H")],
        "gates_b": [GateSpec("X")],
        "description": "Verifies the fundamental identity HZH = X.",
    },
    "H → T → H vs Rx(π/4)": {
        "gates_a": [GateSpec("H"), GateSpec("T"), GateSpec("H")],
        "gates_b": [GateSpec("Rx", (math.pi / 4.0,))],
        "description": "Verifies that HTH equals Rx(π/4) up to a global phase of e^(iπ/8).",
    },
    "S → S vs Z": {
        "gates_a": [GateSpec("S"), GateSpec("S")],
        "gates_b": [GateSpec("Z")],
        "description": "Verifies that two quarter-turn phase gates equal a Pauli-Z gate (S² = Z).",
    },
    "T → T vs S": {
        "gates_a": [GateSpec("T"), GateSpec("T")],
        "gates_b": [GateSpec("S")],
        "description": "Verifies that two T gates equal one S gate (T² = S).",
    },
    "H → X → H vs Z": {
        "gates_a": [GateSpec("H"), GateSpec("X"), GateSpec("H")],
        "gates_b": [GateSpec("Z")],
        "description": "Verifies the dual identity HXH = Z.",
    },
}
