"""Hardware basis-gate decomposition using Qiskit's transpiler."""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Statevector, state_fidelity

from quantum.bloch_math import statevector_to_bloch
from quantum.circuit_builder import GateSpec, build_circuit

DEFAULT_BASIS_GATES: list[str] = ["rz", "sx", "x"]


@dataclass(frozen=True)
class TranspileResult:
    """Comparison between an original circuit and its hardware-basis transpiled version."""

    original_qc: QuantumCircuit
    transpiled_qc: QuantumCircuit
    original_diagram: str
    transpiled_diagram: str
    original_gate_count: int
    transpiled_gate_count: int
    original_depth: int
    transpiled_depth: int
    original_ops_count: dict[str, int]
    basis_gate_counts: dict[str, int]
    sv_original: Statevector
    sv_transpiled: Statevector
    bloch_original: tuple[float, float, float]
    bloch_transpiled: tuple[float, float, float]
    fidelity: float
    operator_equiv: bool


def transpile_to_basis(
    gates: list[GateSpec],
    basis_gates: list[str] | None = None,
    optimization_level: int = 1,
    initial_state: str = "|0⟩",
) -> TranspileResult:
    """Transpile a single-qubit circuit into native hardware basis gates and verify equivalence."""
    target_basis = list(basis_gates) if basis_gates else list(DEFAULT_BASIS_GATES)
    original_qc = build_circuit(gates, initial_state=initial_state)

    transpiled_qc = transpile(
        original_qc,
        basis_gates=target_basis,
        optimization_level=optimization_level,
    )

    sv_original = Statevector.from_instruction(original_qc)
    sv_transpiled = Statevector.from_instruction(transpiled_qc)

    fidelity = float(state_fidelity(sv_original, sv_transpiled))
    fidelity = max(0.0, min(1.0, fidelity))
    operator_equiv = bool(Operator(original_qc).equiv(Operator(transpiled_qc), atol=1e-8))

    orig_counts = {str(k): int(v) for k, v in original_qc.count_ops().items()}
    trans_counts = {str(k): int(v) for k, v in transpiled_qc.count_ops().items()}

    return TranspileResult(
        original_qc=original_qc,
        transpiled_qc=transpiled_qc,
        original_diagram=str(original_qc.draw(output="text")),
        transpiled_diagram=str(transpiled_qc.draw(output="text")),
        original_gate_count=int(sum(orig_counts.values())),
        transpiled_gate_count=int(sum(trans_counts.values())),
        original_depth=int(original_qc.depth()),
        transpiled_depth=int(transpiled_qc.depth()),
        original_ops_count=orig_counts,
        basis_gate_counts=trans_counts,
        sv_original=sv_original,
        sv_transpiled=sv_transpiled,
        bloch_original=statevector_to_bloch(sv_original),
        bloch_transpiled=statevector_to_bloch(sv_transpiled),
        fidelity=fidelity,
        operator_equiv=operator_equiv,
    )
