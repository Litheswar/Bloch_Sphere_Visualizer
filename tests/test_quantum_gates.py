"""Benchmark and validation tests for single-qubit gate execution using Qiskit."""

import math
import numpy as np
import pytest

from quantum.circuit_builder import GateSpec, validate_gate_spec
from quantum.state_analyzer import compute_smooth_trajectory, execute_sequence


def test_benchmark_1_initial_state():
    steps = execute_sequence([], initial_state="|0⟩")
    s0 = steps[0]
    assert np.allclose(s0.statevector.data, [1.0, 0.0], atol=1e-9)
    assert np.allclose(s0.bloch_xyz, (0.0, 0.0, 1.0), atol=1e-9)
    assert math.isclose(s0.prob_0, 1.0, abs_tol=1e-9)
    assert math.isclose(s0.prob_1, 0.0, abs_tol=1e-9)


def test_benchmark_2_pauli_x():
    steps = execute_sequence([GateSpec("X")], initial_state="|0⟩")
    s1 = steps[-1]
    assert np.allclose(s1.statevector.data, [0.0, 1.0], atol=1e-9)
    assert np.allclose(s1.bloch_xyz, (0.0, 0.0, -1.0), atol=1e-9)
    assert math.isclose(s1.prob_0, 0.0, abs_tol=1e-9)
    assert math.isclose(s1.prob_1, 1.0, abs_tol=1e-9)


def test_benchmark_3_hadamard():
    steps = execute_sequence([GateSpec("H")], initial_state="|0⟩")
    s1 = steps[-1]
    inv_sqrt2 = 1.0 / math.sqrt(2)
    assert np.allclose(s1.statevector.data, [inv_sqrt2, inv_sqrt2], atol=1e-9)
    assert np.allclose(s1.bloch_xyz, (1.0, 0.0, 0.0), atol=1e-9)
    assert math.isclose(s1.prob_0, 0.5, abs_tol=1e-9)
    assert math.isclose(s1.prob_1, 0.5, abs_tol=1e-9)


def test_benchmark_4_hadamard_then_z():
    steps = execute_sequence([GateSpec("H"), GateSpec("Z")], initial_state="|0⟩")
    s2 = steps[-1]
    inv_sqrt2 = 1.0 / math.sqrt(2)
    assert np.allclose(s2.statevector.data, [inv_sqrt2, -inv_sqrt2], atol=1e-9)
    assert np.allclose(s2.bloch_xyz, (-1.0, 0.0, 0.0), atol=1e-9)
    assert math.isclose(s2.prob_0, 0.5, abs_tol=1e-9)
    assert math.isclose(s2.prob_1, 0.5, abs_tol=1e-9)


def test_benchmark_5_hadamard_then_s():
    steps = execute_sequence([GateSpec("H"), GateSpec("S")], initial_state="|0⟩")
    s2 = steps[-1]
    inv_sqrt2 = 1.0 / math.sqrt(2)
    assert np.allclose(s2.statevector.data, [inv_sqrt2, 1.0j * inv_sqrt2], atol=1e-9)
    assert np.allclose(s2.bloch_xyz, (0.0, 1.0, 0.0), atol=1e-9)
    assert math.isclose(s2.prob_0, 0.5, abs_tol=1e-9)
    assert math.isclose(s2.prob_1, 0.5, abs_tol=1e-9)


def test_benchmark_6_hzh_equals_x():
    steps_hzh = execute_sequence([GateSpec("H"), GateSpec("Z"), GateSpec("H")], initial_state="|0⟩")
    steps_x = execute_sequence([GateSpec("X")], initial_state="|0⟩")
    assert np.allclose(steps_hzh[-1].bloch_xyz, (0.0, 0.0, -1.0), atol=1e-9)
    assert steps_hzh[-1].statevector.equiv(steps_x[-1].statevector, atol=1e-9)


def test_normalization_and_unit_bloch_length_across_all_gates():
    sequence = [
        GateSpec("H"),
        GateSpec("T"),
        GateSpec("Rx", (math.pi / 3,)),
        GateSpec("Ry", (-math.pi / 5,)),
        GateSpec("Rz", (1.2,)),
        GateSpec("U", (0.7, 1.1, -0.4)),
        GateSpec("Y"),
        GateSpec("S"),
        GateSpec("Z"),
        GateSpec("X"),
    ]
    steps = execute_sequence(sequence, initial_state="|0⟩")
    assert len(steps) == len(sequence) + 1
    for step in steps:
        assert math.isclose(step.norm, 1.0, abs_tol=1e-9)
        assert math.isclose(step.prob_0 + step.prob_1, 1.0, abs_tol=1e-9)
        bx, by, bz = step.bloch_xyz
        assert math.isclose(bx * bx + by * by + bz * bz, 1.0, abs_tol=1e-9)


def test_zero_angle_rotations_preserve_state():
    steps = execute_sequence(
        [GateSpec("H"), GateSpec("Rx", (0.0,)), GateSpec("Ry", (0.0,)), GateSpec("Rz", (0.0,))],
        initial_state="|0⟩",
    )
    h_bloch = steps[1].bloch_xyz
    for step in steps[2:]:
        assert np.allclose(step.bloch_xyz, h_bloch, atol=1e-9)


def test_smooth_trajectory_endpoints():
    steps = execute_sequence([GateSpec("H"), GateSpec("Ry", (math.pi / 2,))], initial_state="|0⟩")
    pts = compute_smooth_trajectory(steps[1].statevector, GateSpec("Ry", (math.pi / 2,)), num_points=12)
    assert len(pts) == 13
    assert np.allclose(pts[0], steps[1].bloch_xyz, atol=1e-9)
    assert np.allclose(pts[-1], steps[2].bloch_xyz, atol=1e-9)


def test_invalid_gate_parameters():
    with pytest.raises(ValueError):
        validate_gate_spec("UNKNOWN", ())
    with pytest.raises(ValueError):
        validate_gate_spec("Rx", ())
    with pytest.raises(ValueError):
        validate_gate_spec("Rx", (float("nan"),))
    with pytest.raises(ValueError):
        validate_gate_spec("U", (1.0, float("inf"), 0.0))
