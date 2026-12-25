"""Tests for circuit comparison, global-phase equivalence, and hardware transpilation."""

import math
import pytest

from quantum.circuit_builder import GateSpec
from quantum.gate_comparator import compare_circuits
from quantum.transpiler import DEFAULT_BASIS_GATES, transpile_to_basis


def test_compare_hzh_vs_x():
    res = compare_circuits(
        [GateSpec("H"), GateSpec("Z"), GateSpec("H")],
        [GateSpec("X")],
        initial_state="|0⟩",
    )
    assert res.operator_equiv is True
    assert res.global_phase_sv_equal is True
    assert math.isclose(res.fidelity, 1.0, abs_tol=1e-9)
    assert math.isclose(res.bloch_dist, 0.0, abs_tol=1e-9)


def test_compare_hth_vs_rx_pi_over_4_global_phase_equivalence():
    res = compare_circuits(
        [GateSpec("H"), GateSpec("T"), GateSpec("H")],
        [GateSpec("Rx", (math.pi / 4.0,))],
        initial_state="|0⟩",
    )
    # HTH = e^(i*pi/8) * Rx(pi/4): physically equivalent, NOT exact matrix/statevector equal
    assert res.operator_equiv is True
    assert res.global_phase_sv_equal is True
    assert res.exact_sv_equal is False
    assert math.isclose(res.fidelity, 1.0, abs_tol=1e-9)
    assert math.isclose(res.bloch_dist, 0.0, abs_tol=1e-9)


def test_compare_distinct_circuits():
    res = compare_circuits(
        [GateSpec("H")],
        [GateSpec("X")],
        initial_state="|0⟩",
    )
    assert res.operator_equiv is False
    assert res.global_phase_sv_equal is False
    assert res.exact_sv_equal is False
    assert res.fidelity < 0.9


def test_transpile_to_rz_sx_x_preserves_state_and_operator():
    gates = [GateSpec("H"), GateSpec("T"), GateSpec("Ry", (0.7,)), GateSpec("U", (0.4, 1.1, 2.2))]
    res = transpile_to_basis(gates, basis_gates=DEFAULT_BASIS_GATES, optimization_level=1)

    assert set(res.basis_gate_counts.keys()).issubset(set(DEFAULT_BASIS_GATES))
    assert res.operator_equiv is True
    assert math.isclose(res.fidelity, 1.0, abs_tol=1e-9)
    assert res.transpiled_gate_count >= 1
