"""Bloch sphere mathematics and single-qubit state conversions."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from qiskit.quantum_info import Statevector

REFERENCE_STATES: dict[str, dict[str, Any]] = {
    "|0⟩": {
        "label": "|0⟩",
        "name": "Computational Zero (North Pole)",
        "amplitudes": [1.0 + 0.0j, 0.0 + 0.0j],
        "description": "The ground state of a qubit. Measuring it in the standard basis always yields 0.",
        "geometry": "Points straight up along the +Z axis at (0, 0, +1).",
    },
    "|1⟩": {
        "label": "|1⟩",
        "name": "Computational One (South Pole)",
        "amplitudes": [0.0 + 0.0j, 1.0 + 0.0j],
        "description": "The excited state of a qubit. Measuring it in the standard basis always yields 1.",
        "geometry": "Points straight down along the -Z axis at (0, 0, -1).",
    },
    "|+⟩": {
        "label": "|+⟩",
        "name": "Plus State (Equal Superposition)",
        "amplitudes": [1.0 / math.sqrt(2), 1.0 / math.sqrt(2)],
        "description": "An equal superposition of |0⟩ and |1⟩ with 0° relative phase. Measuring yields 50% 0 and 50% 1.",
        "geometry": "Lies on the equator along the +X axis at (+1, 0, 0).",
    },
    "|−⟩": {
        "label": "|−⟩",
        "name": "Minus State (Opposite-Phase Superposition)",
        "amplitudes": [1.0 / math.sqrt(2), -1.0 / math.sqrt(2)],
        "description": "An equal superposition of |0⟩ and |1⟩ with a 180° (π) relative phase. Same Z-basis probabilities as |+⟩, opposite X-basis outcome.",
        "geometry": "Lies on the equator along the -X axis at (-1, 0, 0).",
    },
    "|+i⟩": {
        "label": "|+i⟩",
        "name": "Right-Circular State (+Y)",
        "amplitudes": [1.0 / math.sqrt(2), 1.0j / math.sqrt(2)],
        "description": "An equal superposition with a +90° (π/2) relative phase on |1⟩.",
        "geometry": "Lies on the equator along the +Y axis at (0, +1, 0).",
    },
    "|−i⟩": {
        "label": "|−i⟩",
        "name": "Left-Circular State (−Y)",
        "amplitudes": [1.0 / math.sqrt(2), -1.0j / math.sqrt(2)],
        "description": "An equal superposition with a −90° (−π/2) relative phase on |1⟩.",
        "geometry": "Lies on the equator along the -Y axis at (0, -1, 0).",
    },
}


def _extract_amplitudes(state: Statevector | np.ndarray | list[complex] | tuple[complex, complex]) -> tuple[complex, complex]:
    """Extract and validate single-qubit amplitudes (alpha, beta) from a state."""
    if isinstance(state, Statevector):
        data = np.asarray(state.data, dtype=complex)
    else:
        data = np.asarray(state, dtype=complex)

    if data.shape != (2,):
        raise ValueError(f"Expected a single-qubit statevector of length 2, got shape {data.shape}.")
    if not np.all(np.isfinite(data)):
        raise ValueError("Statevector contains NaN or infinite values.")

    norm = float(np.linalg.norm(data))
    if norm < 1e-12:
        raise ValueError("Statevector has zero norm and cannot represent a quantum state.")
    if not math.isclose(norm, 1.0, abs_tol=1e-6):
        data = data / norm

    return complex(data[0]), complex(data[1])


def statevector_to_bloch(
    state: Statevector | np.ndarray | list[complex] | tuple[complex, complex],
) -> tuple[float, float, float]:
    """Convert a single-qubit pure statevector |ψ⟩ = α|0⟩ + β|1⟩ to Bloch coordinates (x, y, z)."""
    alpha, beta = _extract_amplitudes(state)
    cross = np.conj(alpha) * beta
    x = float(2.0 * np.real(cross))
    y = float(2.0 * np.imag(cross))
    z = float(abs(alpha) ** 2 - abs(beta) ** 2)

    # Clamp minor floating-point overshoot beyond [-1, 1]
    x = max(-1.0, min(1.0, x))
    y = max(-1.0, min(1.0, y))
    z = max(-1.0, min(1.0, z))
    return (x, y, z)


def statevector_to_spherical(
    state: Statevector | np.ndarray | list[complex] | tuple[complex, complex],
    pole_tol: float = 1e-12,
) -> tuple[float, float]:
    """Convert a single-qubit statevector to Bloch spherical angles (theta, phi) in radians.

    theta in [0, pi], phi in [0, 2*pi).
    At the north (|0⟩) and south (|1⟩) poles, phi is conventionally set to 0.0.
    """
    alpha, beta = _extract_amplitudes(state)
    abs_alpha = min(1.0, abs(alpha))
    abs_beta = min(1.0, abs(beta))

    # Polar angle theta = 2 * arccos(|alpha|) = 2 * arcsin(|beta|)
    theta = float(2.0 * math.atan2(abs_beta, abs_alpha))

    if abs_alpha < pole_tol or abs_beta < pole_tol:
        return (theta, 0.0)

    # Relative phase phi = arg(beta) - arg(alpha) wrapped to [0, 2*pi)
    phi = float(np.angle(beta) - np.angle(alpha)) % (2.0 * math.pi)
    if math.isclose(phi, 2.0 * math.pi, abs_tol=1e-12):
        phi = 0.0
    return (theta, phi)


def bloch_to_statevector(x: float, y: float, z: float) -> Statevector:
    """Convert Bloch sphere coordinates (x, y, z) to a normalized Qiskit Statevector."""
    vec = np.array([x, y, z], dtype=float)
    if not np.all(np.isfinite(vec)):
        raise ValueError("Bloch coordinates must be finite numbers.")
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        raise ValueError("Zero vector cannot be mapped to a pure quantum state on the Bloch sphere.")
    x_n, y_n, z_n = (vec / norm).tolist()
    z_n = max(-1.0, min(1.0, z_n))

    if math.isclose(z_n, 1.0, abs_tol=1e-12):
        return Statevector([1.0 + 0.0j, 0.0 + 0.0j])
    if math.isclose(z_n, -1.0, abs_tol=1e-12):
        return Statevector([0.0 + 0.0j, 1.0 + 0.0j])

    theta = math.acos(z_n)
    phi = math.atan2(y_n, x_n)
    alpha = math.cos(theta / 2.0) + 0.0j
    beta = complex(math.cos(phi), math.sin(phi)) * math.sin(theta / 2.0)
    return Statevector([alpha, beta])


def bloch_distance(
    b1: tuple[float, float, float],
    b2: tuple[float, float, float],
) -> float:
    """Return Euclidean distance between two Bloch vectors."""
    return float(math.dist(b1, b2))


def format_complex(c: complex, precision: int = 3) -> str:
    """Format a complex number cleanly for display, suppressing -0.000 artifacts."""
    re = 0.0 if abs(c.real) < 10 ** (-(precision + 2)) else c.real
    im = 0.0 if abs(c.imag) < 10 ** (-(precision + 2)) else c.imag

    if abs(im) < 10 ** (-(precision + 1)):
        return f"{re:.{precision}f}"
    if abs(re) < 10 ** (-(precision + 1)):
        return f"{im:.{precision}f}i"
    sign = "+" if im >= 0 else "−"
    return f"{re:.{precision}f} {sign} {abs(im):.{precision}f}i"


def format_statevector_ket(
    state: Statevector | np.ndarray | list[complex] | tuple[complex, complex],
    precision: int = 3,
) -> str:
    """Format a single-qubit statevector in Dirac ket notation."""
    alpha, beta = _extract_amplitudes(state)
    eps = 10 ** (-(precision + 1))

    if abs(beta) < eps:
        return f"({format_complex(alpha, precision)})|0⟩" if not math.isclose(alpha.real, 1.0, abs_tol=eps) or abs(alpha.imag) > eps else "|0⟩"
    if abs(alpha) < eps:
        return f"({format_complex(beta, precision)})|1⟩" if not math.isclose(beta.real, 1.0, abs_tol=eps) or abs(beta.imag) > eps else "|1⟩"

    a_str = format_complex(alpha, precision)
    b_str = format_complex(beta, precision)
    if " " in a_str:
        a_str = f"({a_str})"
    if " " in b_str:
        b_str = f"({b_str})"
    return f"{a_str}|0⟩ + {b_str}|1⟩"
