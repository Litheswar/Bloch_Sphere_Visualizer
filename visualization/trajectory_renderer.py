"""Trajectory computation for multi-step single-qubit evolution on the Bloch sphere."""

from __future__ import annotations

from quantum.circuit_builder import GateSpec
from quantum.state_analyzer import StateStep, compute_smooth_trajectory


def build_trajectory_points(
    history: list[StateStep],
    gates: list[GateSpec],
    active_step: int,
    points_per_gate: int = 24,
) -> tuple[list[float], list[float], list[float], list[str]]:
    """Build smooth Bloch sphere trajectory coordinates from step 0 up to active_step.

    Returns (xs, ys, zs, hover_texts).
    """
    if not history or active_step <= 0:
        return [], [], [], []

    max_step = min(active_step, len(history) - 1, len(gates))
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    texts: list[str] = []

    for idx in range(max_step):
        prev_step = history[idx]
        gate = gates[idx]
        arc = compute_smooth_trajectory(prev_step.statevector, gate, num_points=points_per_gate)
        for p_idx, (px, py, pz) in enumerate(arc):
            if idx > 0 and p_idx == 0:
                continue
            xs.append(px)
            ys.append(py)
            zs.append(pz)
            texts.append(f"Step {idx + 1}: {gate.label}")

    return xs, ys, zs, texts
