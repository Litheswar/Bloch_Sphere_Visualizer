"""Tests for Bloch sphere mathematics, coordinate conversions, and phase properties."""

import math
import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from quantum.bloch_math import (
    REFERENCE_STATES,
    bloch_distance,
    bloch_to_statevector,
    format_complex,
    statevector_to_bloch,
    statevector_to_spherical,
)


def test_reference_states_bloch_coordinates():
    expected = {
        "|0⟩": (0.0, 0.0, 1.0),
        "|1⟩": (0.0, 0.0, -1.0),
        "|+⟩": (1.0, 0.0, 0.0),
        "|−⟩": (-1.0, 0.0, 0.0),
        "|+i⟩": (0.0, 1.0, 0.0),
        "|−i⟩": (0.0, -1.0, 0.0),
    }
    for label, exp_xyz in expected.items():
        sv = Statevector(REFERENCE_STATES[label]["amplitudes"])
        xyz = statevector_to_bloch(sv)
        assert np.allclose(xyz, exp_xyz, atol=1e-9), f"Mismatch for {label}: {xyz} != {exp_xyz}"


def test_spherical_poles_no_division_by_zero():
    theta_0, phi_0 = statevector_to_spherical(Statevector([1.0, 0.0]))
    assert math.isclose(theta_0, 0.0, abs_tol=1e-12)
    assert math.isclose(phi_0, 0.0, abs_tol=1e-12)

    theta_1, phi_1 = statevector_to_spherical(Statevector([0.0, 1.0]))
    assert math.isclose(theta_1, math.pi, abs_tol=1e-12)
    assert math.isclose(phi_1, 0.0, abs_tol=1e-12)


def test_global_phase_invariance():
    base = Statevector([1.0 / math.sqrt(2), 1.0j / math.sqrt(2)])
    base_xyz = statevector_to_bloch(base)
    base_sph = statevector_to_spherical(base)

    for gamma in [0.3, math.pi / 3, math.pi, -1.7]:
        shifted = Statevector(np.exp(1j * gamma) * base.data)
        assert np.allclose(statevector_to_bloch(shifted), base_xyz, atol=1e-9)
        assert np.allclose(statevector_to_spherical(shifted), base_sph, atol=1e-9)


def test_relative_phase_moves_equator():
    for phi in [0.0, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2]:
        sv = Statevector([1.0 / math.sqrt(2), np.exp(1j * phi) / math.sqrt(2)])
        x, y, z = statevector_to_bloch(sv)
        assert math.isclose(x, math.cos(phi), abs_tol=1e-9)
        assert math.isclose(y, math.sin(phi), abs_tol=1e-9)
        assert math.isclose(z, 0.0, abs_tol=1e-9)


def test_bloch_to_statevector_round_trip():
    test_vectors = [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (1.0 / math.sqrt(3), 1.0 / math.sqrt(3), 1.0 / math.sqrt(3)),
    ]
    for xyz in test_vectors:
        sv = bloch_to_statevector(*xyz)
        recovered = statevector_to_bloch(sv)
        assert np.allclose(recovered, xyz, atol=1e-9)
        assert math.isclose(np.linalg.norm(sv.data), 1.0, abs_tol=1e-9)


def test_bloch_distance_and_formatting():
    assert math.isclose(bloch_distance((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)), 2.0, abs_tol=1e-12)
    assert format_complex(0.0 - 0.0j, precision=3) == "0.000"
    assert format_complex(0.5 + 0.5j, precision=2) == "0.50 + 0.50i"


def test_invalid_bloch_inputs():
    with pytest.raises(ValueError):
        bloch_to_statevector(0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        bloch_to_statevector(float("nan"), 0.0, 1.0)
    with pytest.raises(ValueError):
        statevector_to_bloch(np.array([0.0, 0.0]))
