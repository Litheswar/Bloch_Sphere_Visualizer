"""Interactive 3D Bloch sphere renderer using Plotly."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import plotly.graph_objects as go

from quantum.bloch_math import format_complex
from quantum.state_analyzer import StateStep


def _sphere_mesh(resolution: int = 36) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def _circle_coords(plane: str, n: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0, 2 * np.pi, n)
    zeros = np.zeros_like(t)
    if plane == "xy":
        return np.cos(t), np.sin(t), zeros
    if plane == "xz":
        return np.cos(t), zeros, np.sin(t)
    return zeros, np.cos(t), np.sin(t)


def create_bloch_figure(
    current_step: StateStep,
    history: Sequence[StateStep] | None = None,
    trajectory_xyz: tuple[list[float], list[float], list[float], list[str]] | None = None,
    secondary_step: StateStep | None = None,
    primary_name: str = "Current State",
    secondary_name: str = "Comparison State",
    height: int = 560,
) -> go.Figure:
    """Create a polished interactive 3D Bloch sphere Plotly figure."""
    fig = go.Figure()

    # 1. Translucent unit sphere
    sx, sy, sz = _sphere_mesh(36)
    fig.add_trace(
        go.Surface(
            x=sx,
            y=sy,
            z=sz,
            opacity=0.11,
            colorscale=[[0, "#1E293B"], [1, "#334155"]],
            showscale=False,
            hoverinfo="skip",
            name="Bloch Sphere",
            showlegend=False,
        )
    )

    # 2. Subtle reference circles (equator and meridians)
    for plane, color, width in [
        ("xy", "rgba(148, 163, 184, 0.32)", 1.5),
        ("xz", "rgba(148, 163, 184, 0.16)", 1.0),
        ("yz", "rgba(148, 163, 184, 0.16)", 1.0),
    ]:
        cx, cy, cz = _circle_coords(plane)
        fig.add_trace(
            go.Scatter3d(
                x=cx,
                y=cy,
                z=cz,
                mode="lines",
                line=dict(color=color, width=width),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # 3. X, Y, Z axes
    axis_lim = 1.22
    axes = [
        ([-axis_lim, axis_lim], [0, 0], [0, 0], "rgba(248, 113, 113, 0.45)"),
        ([0, 0], [-axis_lim, axis_lim], [0, 0], "rgba(52, 211, 153, 0.45)"),
        ([0, 0], [0, 0], [-axis_lim, axis_lim], "rgba(96, 165, 250, 0.45)"),
    ]
    for ax_x, ax_y, ax_z, ax_color in axes:
        fig.add_trace(
            go.Scatter3d(
                x=ax_x,
                y=ax_y,
                z=ax_z,
                mode="lines",
                line=dict(color=ax_color, width=2.2),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # 4. Pole & equatorial labels
    labels = [
        (0.0, 0.0, 1.34, "|0⟩ (+Z)", "#93C5FD"),
        (0.0, 0.0, -1.36, "|1⟩ (−Z)", "#93C5FD"),
        (1.34, 0.0, 0.0, "|+⟩ (+X)", "#FCA5A5"),
        (-1.34, 0.0, 0.0, "|−⟩ (−X)", "#FCA5A5"),
        (0.0, 1.34, 0.0, "|+i⟩ (+Y)", "#6EE7B7"),
        (0.0, -1.34, 0.0, "|−i⟩ (−Y)", "#6EE7B7"),
    ]
    fig.add_trace(
        go.Scatter3d(
            x=[l[0] for l in labels],
            y=[l[1] for l in labels],
            z=[l[2] for l in labels],
            mode="text",
            text=[l[3] for l in labels],
            textfont=dict(size=12, color=[l[4] for l in labels], family="Inter, Segoe UI, sans-serif"),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # 5. Trajectory arc
    if trajectory_xyz and len(trajectory_xyz[0]) > 1:
        tx, ty, tz, ttext = trajectory_xyz
        fig.add_trace(
            go.Scatter3d(
                x=tx,
                y=ty,
                z=tz,
                mode="lines",
                line=dict(color="#A78BFA", width=5),
                text=ttext,
                hovertemplate="%{text}<br>(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>",
                name="State Trajectory",
            )
        )

    # 6. Initial & intermediate step markers
    if history and len(history) > 0:
        init = history[0]
        ix, iy, iz = init.bloch_xyz
        fig.add_trace(
            go.Scatter3d(
                x=[ix],
                y=[iy],
                z=[iz],
                mode="markers",
                marker=dict(size=6, color="#10B981", symbol="diamond", line=dict(color="#ECFDF5", width=1)),
                hovertemplate=(
                    f"<b>Step 0: {init.gate_label}</b><br>"
                    f"Bloch: ({ix:.3f}, {iy:.3f}, {iz:.3f})<br>"
                    f"P(0)={init.prob_0*100:.1f}%, P(1)={init.prob_1*100:.1f}%<extra></extra>"
                ),
                name="Initial State",
            )
        )

        # Intermediate points strictly between 0 and current_step.step
        inter = [s for s in history[1:] if s.step < current_step.step]
        if inter:
            fig.add_trace(
                go.Scatter3d(
                    x=[s.bloch_xyz[0] for s in inter],
                    y=[s.bloch_xyz[1] for s in inter],
                    z=[s.bloch_xyz[2] for s in inter],
                    mode="markers",
                    marker=dict(size=5, color="#8B5CF6", line=dict(color="#EDE9FE", width=1)),
                    text=[f"Step {s.step}: {s.gate_label}" for s in inter],
                    hovertemplate="<b>%{text}</b><br>Bloch: (%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>",
                    name="Intermediate States",
                )
            )

    # 7. Primary current state vector (shaft + tip marker + cone)
    cx, cy, cz = current_step.bloch_xyz
    fig.add_trace(
        go.Scatter3d(
            x=[0.0, cx],
            y=[0.0, cy],
            z=[0.0, cz],
            mode="lines",
            line=dict(color="#38BDF8", width=7),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Cone(
            x=[cx * 0.92],
            y=[cy * 0.92],
            z=[cz * 0.92],
            u=[cx * 0.16],
            v=[cy * 0.16],
            w=[cz * 0.16],
            sizemode="absolute",
            sizeref=0.14,
            anchor="tail",
            colorscale=[[0, "#38BDF8"], [1, "#0EA5E9"]],
            showscale=False,
            hoverinfo="skip",
            showlegend=False,
        )
    )
    hover_primary = (
        f"<b>{primary_name} (Step {current_step.step}: {current_step.gate_label})</b><br>"
        f"α = {format_complex(current_step.alpha)} | β = {format_complex(current_step.beta)}<br>"
        f"Bloch: ({cx:.3f}, {cy:.3f}, {cz:.3f})<br>"
        f"θ = {math.degrees(current_step.theta):.1f}°, φ = {math.degrees(current_step.phi):.1f}°<br>"
        f"P(0) = {current_step.prob_0*100:.1f}% | P(1) = {current_step.prob_1*100:.1f}%<extra></extra>"
    )
    fig.add_trace(
        go.Scatter3d(
            x=[cx],
            y=[cy],
            z=[cz],
            mode="markers",
            marker=dict(size=8, color="#38BDF8", line=dict(color="#F8FAFC", width=1.5)),
            hovertemplate=hover_primary,
            name=primary_name,
        )
    )

    # 8. Optional secondary comparison vector
    if secondary_step is not None:
        bx, by, bz = secondary_step.bloch_xyz
        fig.add_trace(
            go.Scatter3d(
                x=[0.0, bx],
                y=[0.0, by],
                z=[0.0, bz],
                mode="lines",
                line=dict(color="#F59E0B", width=5, dash="dash"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[bx],
                y=[by],
                z=[bz],
                mode="markers",
                marker=dict(size=7, color="#F59E0B", symbol="cross", line=dict(color="#FEF3C7", width=1.2)),
                hovertemplate=(
                    f"<b>{secondary_name}</b><br>"
                    f"Bloch: ({bx:.3f}, {by:.3f}, {bz:.3f})<br>"
                    f"P(0)={secondary_step.prob_0*100:.1f}%, P(1)={secondary_step.prob_1*100:.1f}%<extra></extra>"
                ),
                name=secondary_name,
            )
        )

    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=12, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(15, 23, 42, 0.72)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
            font=dict(color="#E2E8F0", size=11),
        ),
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            aspectmode="cube",
            xaxis=dict(
                range=[-1.48, 1.48],
                showbackground=False,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                title="",
            ),
            yaxis=dict(
                range=[-1.48, 1.48],
                showbackground=False,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                title="",
            ),
            zaxis=dict(
                range=[-1.48, 1.48],
                showbackground=False,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                title="",
            ),
            camera=dict(eye=dict(x=1.42, y=1.32, z=0.95)),
        ),
    )
    return fig
