"""Quantum computing engine for single-qubit circuits, statevectors, and Bloch geometry."""

from quantum.bloch_math import (
    REFERENCE_STATES,
    bloch_distance,
    bloch_to_statevector,
    format_complex,
    format_statevector_ket,
    statevector_to_bloch,
    statevector_to_spherical,
)
from quantum.circuit_builder import (
    EXAMPLE_SEQUENCES,
    GATE_DEFINITIONS,
    GateSpec,
    append_gate,
    build_circuit,
    build_initial_state_circuit,
    get_gate_matrix,
    validate_gate_spec,
)
from quantum.gate_comparator import (
    COMPARISON_PRESETS,
    ComparisonResult,
    compare_circuits,
)
from quantum.state_analyzer import (
    StateStep,
    analyze_state,
    compute_probabilities,
    compute_smooth_trajectory,
    execute_sequence,
)
from quantum.transpiler import (
    DEFAULT_BASIS_GATES,
    TranspileResult,
    transpile_to_basis,
)

__all__ = [
    "REFERENCE_STATES",
    "bloch_distance",
    "bloch_to_statevector",
    "format_complex",
    "format_statevector_ket",
    "statevector_to_bloch",
    "statevector_to_spherical",
    "EXAMPLE_SEQUENCES",
    "GATE_DEFINITIONS",
    "GateSpec",
    "append_gate",
    "build_circuit",
    "build_initial_state_circuit",
    "get_gate_matrix",
    "validate_gate_spec",
    "COMPARISON_PRESETS",
    "ComparisonResult",
    "compare_circuits",
    "StateStep",
    "analyze_state",
    "compute_probabilities",
    "compute_smooth_trajectory",
    "execute_sequence",
    "DEFAULT_BASIS_GATES",
    "TranspileResult",
    "transpile_to_basis",
]
