"""Quantum circuit construction, gate definitions, and input validation using Qiskit."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


@dataclass(frozen=True)
class GateSpec:
    """Immutable specification of a single-qubit quantum gate."""

    name: str
    params: tuple[float, ...] = field(default_factory=tuple)
    label: str = ""

    def __post_init__(self) -> None:
        validate_gate_spec(self.name, self.params)
        if not self.label:
            object.__setattr__(self, "label", format_gate_label(self.name, self.params))


GATE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "X": {
        "name": "Pauli-X",
        "symbol": "X",
        "param_names": (),
        "default_params": (),
        "summary": "Bit-flip gate: swaps |0⟩ and |1⟩.",
        "bloch_action": "Rotates the Bloch vector by 180° (π radians) around the X-axis.",
        "what_happens": "Flips the qubit between |0⟩ and |1⟩ (just like a classical NOT gate on basis states).",
        "why": "A 180° rotation around the X-axis swaps the north pole (+Z) and south pole (−Z).",
        "observe": "For |0⟩ or |1⟩, measurement probabilities invert completely. For |+⟩, the state stays unchanged.",
    },
    "Y": {
        "name": "Pauli-Y",
        "symbol": "Y",
        "param_names": (),
        "default_params": (),
        "summary": "Bit-and-phase flip gate.",
        "bloch_action": "Rotates the Bloch vector by 180° (π radians) around the Y-axis.",
        "what_happens": "Flips |0⟩ ↔ |1⟩ while also introducing an imaginary phase factor (±i).",
        "why": "A 180° rotation around the Y-axis maps +Z to −Z and swaps +X with −X.",
        "observe": "Watch the Bloch vector flip across the Y-axis; |+i⟩ and |−i⟩ remain fixed.",
    },
    "Z": {
        "name": "Pauli-Z",
        "symbol": "Z",
        "param_names": (),
        "default_params": (),
        "summary": "Phase-flip gate: leaves |0⟩ unchanged and negates |1⟩.",
        "bloch_action": "Rotates the Bloch vector by 180° (π radians) around the Z-axis.",
        "what_happens": "Flips the relative phase of |1⟩ by 180° without changing Z-basis probabilities.",
        "why": "Rotations around the Z-axis only change the azimuthal angle φ, keeping height z constant.",
        "observe": "P(0) and P(1) stay the same, while superposition states like |+⟩ flip to |−⟩.",
    },
    "H": {
        "name": "Hadamard",
        "symbol": "H",
        "param_names": (),
        "default_params": (),
        "summary": "Creates an equal superposition from |0⟩ or |1⟩.",
        "bloch_action": "Rotates by 180° around the diagonal axis halfway between X and Z.",
        "what_happens": "Transforms a definite basis state (|0⟩ or |1⟩) into a 50/50 superposition (|+⟩ or |−⟩).",
        "why": "The Hadamard rotation swaps the Z-axis and X-axis on the Bloch sphere.",
        "observe": "Starting from |0⟩, the vector moves from the north pole to (+1, 0, 0) on the equator.",
    },
    "S": {
        "name": "S Gate (Phase π/2)",
        "symbol": "S",
        "param_names": (),
        "default_params": (),
        "summary": "Quarter-turn phase gate (90° around Z).",
        "bloch_action": "Rotates the Bloch vector by 90° (π/2 radians) around the Z-axis.",
        "what_happens": "Adds a +90° relative phase to the |1⟩ component without changing P(0) or P(1).",
        "why": "S is the square root of Z (S² = Z), rotating halfway to a full phase flip.",
        "observe": "If the qubit is at |+⟩, S moves it to |+i⟩ along the +Y axis.",
    },
    "T": {
        "name": "T Gate (π/8 Gate)",
        "symbol": "T",
        "param_names": (),
        "default_params": (),
        "summary": "Eighth-turn phase gate (45° around Z).",
        "bloch_action": "Rotates the Bloch vector by 45° (π/4 radians) around the Z-axis.",
        "what_happens": "Adds a +45° relative phase to |1⟩ without changing Z-basis probabilities.",
        "why": "T is the fourth root of Z (T⁴ = Z) and is essential for universal quantum computing.",
        "observe": "On the equator, the vector advances 45° counter-clockwise; at the poles, it stays fixed.",
    },
    "Rx": {
        "name": "Rx(θ) Rotation",
        "symbol": "Rx",
        "param_names": ("θ",),
        "default_params": (math.pi / 2,),
        "summary": "Continuous rotation around the X-axis by angle θ.",
        "bloch_action": "Rotates the Bloch vector by angle θ around the X-axis.",
        "what_happens": "Smoothly tilts the qubit state around the X-axis by the chosen angle θ.",
        "why": "Rx(θ) = exp(−i θ X / 2) generates a continuous rotation in the Y–Z plane.",
        "observe": "Watch the vector trace an arc in the Y–Z plane; θ = π reproduces Pauli-X (up to global phase).",
    },
    "Ry": {
        "name": "Ry(θ) Rotation",
        "symbol": "Ry",
        "param_names": ("θ",),
        "default_params": (math.pi / 2,),
        "summary": "Continuous rotation around the Y-axis by angle θ.",
        "bloch_action": "Rotates the Bloch vector by angle θ around the Y-axis.",
        "what_happens": "Smoothly tilts the qubit state around the Y-axis with real-valued amplitudes.",
        "why": "Ry(θ) = exp(−i θ Y / 2) moves states along the X–Z plane without introducing complex phases.",
        "observe": "Starting at |0⟩, Ry(90°) moves the qubit to |+⟩, and Ry(180°) reaches |1⟩.",
    },
    "Rz": {
        "name": "Rz(θ) Rotation",
        "symbol": "Rz",
        "param_names": ("θ",),
        "default_params": (math.pi / 2,),
        "summary": "Continuous rotation around the Z-axis by angle θ.",
        "bloch_action": "Rotates the Bloch vector by angle θ around the Z-axis.",
        "what_happens": "Changes the relative phase between |0⟩ and |1⟩ by θ without altering P(0) or P(1).",
        "why": "Rz(θ) = exp(−i θ Z / 2) rotates states horizontally around the Z-axis.",
        "observe": "Points on the equator circle around the Z-axis; poles |0⟩ and |1⟩ remain stationary.",
    },
    "U": {
        "name": "Universal U(θ, φ, λ)",
        "symbol": "U",
        "param_names": ("θ", "φ", "λ"),
        "default_params": (math.pi / 2, 0.0, math.pi),
        "summary": "General single-qubit unitary gate with 3 Euler angles.",
        "bloch_action": "Performs any arbitrary single-qubit rotation on the Bloch sphere.",
        "what_happens": "Applies Qiskit's universal U(θ, φ, λ) gate, capable of reaching any point on the sphere.",
        "why": "Every single-qubit unitary operation can be parameterized by three real angles (θ, φ, λ).",
        "observe": "For example, U(π/2, 0, π) reproduces the Hadamard gate H.",
    },
}


def format_gate_label(name: str, params: tuple[float, ...] | list[float]) -> str:
    """Create a human-readable label for a gate and its parameters (in radians/degrees)."""
    if not params:
        return name
    deg_parts = [f"{math.degrees(p):.1f}°" for p in params]
    return f"{name}({', '.join(deg_parts)})"


def validate_gate_spec(name: str, params: tuple[float, ...] | list[float]) -> None:
    """Validate gate name and parameter count/values."""
    if name not in GATE_DEFINITIONS:
        raise ValueError(f"Unsupported gate '{name}'. Supported gates: {', '.join(GATE_DEFINITIONS.keys())}.")
    expected = len(GATE_DEFINITIONS[name]["param_names"])
    if len(params) != expected:
        raise ValueError(f"Gate '{name}' expects {expected} parameter(s), got {len(params)}.")
    for idx, val in enumerate(params):
        if not isinstance(val, (int, float, np.floating, np.integer)) or not math.isfinite(float(val)):
            raise ValueError(f"Parameter {idx + 1} for gate '{name}' must be a finite real number, got {val!r}.")


def build_initial_state_circuit(initial_state: str = "|0⟩") -> QuantumCircuit:
    """Construct a Qiskit QuantumCircuit that prepares a standard reference state from |0⟩."""
    qc = QuantumCircuit(1)
    if initial_state == "|0⟩":
        pass
    elif initial_state == "|1⟩":
        qc.x(0)
    elif initial_state == "|+⟩":
        qc.h(0)
    elif initial_state == "|−⟩":
        qc.x(0)
        qc.h(0)
    elif initial_state == "|+i⟩":
        qc.h(0)
        qc.s(0)
    elif initial_state == "|−i⟩":
        qc.h(0)
        qc.sdg(0)
    else:
        raise ValueError(f"Unsupported initial state '{initial_state}'.")
    return qc


def append_gate(qc: QuantumCircuit, gate: GateSpec) -> QuantumCircuit:
    """Append a single GateSpec to a Qiskit QuantumCircuit (in-place) and return it."""
    validate_gate_spec(gate.name, gate.params)
    n = gate.name
    p = [float(x) for x in gate.params]

    if n == "X":
        qc.x(0)
    elif n == "Y":
        qc.y(0)
    elif n == "Z":
        qc.z(0)
    elif n == "H":
        qc.h(0)
    elif n == "S":
        qc.s(0)
    elif n == "T":
        qc.t(0)
    elif n == "Rx":
        qc.rx(p[0], 0)
    elif n == "Ry":
        qc.ry(p[0], 0)
    elif n == "Rz":
        qc.rz(p[0], 0)
    elif n == "U":
        qc.u(p[0], p[1], p[2], 0)
    return qc


def build_circuit(gates: list[GateSpec], initial_state: str = "|0⟩") -> QuantumCircuit:
    """Build a complete single-qubit Qiskit QuantumCircuit from initial state and gate list."""
    qc = build_initial_state_circuit(initial_state)
    for gate in gates:
        append_gate(qc, gate)
    return qc


def get_gate_matrix(gate: GateSpec) -> np.ndarray:
    """Return the exact 2x2 unitary matrix of a GateSpec using Qiskit Operator."""
    qc = QuantumCircuit(1)
    append_gate(qc, gate)
    return np.asarray(Operator(qc).data, dtype=complex)


EXAMPLE_SEQUENCES: dict[str, list[GateSpec]] = {
    "Pauli-X (Bit Flip)": [GateSpec("X")],
    "Hadamard (Superposition)": [GateSpec("H")],
    "H → Z (Minus State)": [GateSpec("H"), GateSpec("Z")],
    "H → S (Plus-i State)": [GateSpec("H"), GateSpec("S")],
    "H → Z → H (Equivalent to X)": [GateSpec("H"), GateSpec("Z"), GateSpec("H")],
    "Rx(90°)": [GateSpec("Rx", (math.pi / 2,))],
    "Ry(90°)": [GateSpec("Ry", (math.pi / 2,))],
    "Rz(90°)": [GateSpec("Rz", (math.pi / 2,))],
}
