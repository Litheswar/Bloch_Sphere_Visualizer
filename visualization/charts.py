"""Supporting Plotly charts for measurement probabilities, amplitudes, and phase."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go


def create_probability_chart(prob_0: float, prob_1: float, title: str = "Measurement Probabilities") -> go.Figure:
    """Create a clean horizontal or vertical probability bar chart for |0⟩ and |1⟩."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=["|0⟩", "|1⟩"],
                y=[prob_0 * 100.0, prob_1 * 100.0],
                text=[f"{prob_0 * 100:.1f}%", f"{prob_1 * 100:.1f}%"],
                textposition="outside",
                textfont=dict(color="#E2E8F0", size=13),
                marker=dict(
                    color=["#38BDF8", "#8B5CF6"],
                    line=dict(color=["#7DD3FC", "#C4B5FD"], width=1.2),
                ),
                width=0.45,
                hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F1F5F9", size=14), x=0.02),
        height=245,
        margin=dict(l=28, r=16, t=38, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(
            range=[0, 118],
            title="Probability (%)",
            title_font=dict(color="#94A3B8", size=11),
            tickfont=dict(color="#94A3B8", size=11),
            gridcolor="rgba(148, 163, 184, 0.12)",
            zeroline=False,
        ),
        xaxis=dict(
            tickfont=dict(color="#F1F5F9", size=13),
            showgrid=False,
        ),
        showlegend=False,
    )
    return fig


def create_amplitude_chart(alpha: complex, beta: complex) -> go.Figure:
    """Visualize Real and Imaginary parts of complex amplitudes α and β."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Real",
                x=["α (|0⟩)", "β (|1⟩)"],
                y=[alpha.real, beta.real],
                marker_color="#38BDF8",
                hovertemplate="Re(%{x}) = %{y:.4f}<extra></extra>",
            ),
            go.Bar(
                name="Imaginary",
                x=["α (|0⟩)", "β (|1⟩)"],
                y=[alpha.imag, beta.imag],
                marker_color="#A78BFA",
                hovertemplate="Im(%{x}) = %{y:.4f}<extra></extra>",
            ),
        ]
    )
    fig.update_layout(
        title=dict(text="Complex Amplitudes (Real & Imag)", font=dict(color="#F1F5F9", size=14), x=0.02),
        barmode="group",
        height=245,
        margin=dict(l=28, r=16, t=38, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color="#CBD5E1", size=11),
        ),
        yaxis=dict(
            range=[-1.15, 1.15],
            tickfont=dict(color="#94A3B8", size=11),
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.3)",
        ),
        xaxis=dict(tickfont=dict(color="#F1F5F9", size=12)),
    )
    return fig


def create_comparison_probability_chart(
    probs_a: tuple[float, float],
    probs_b: tuple[float, float],
    label_a: str = "Circuit A",
    label_b: str = "Circuit B",
) -> go.Figure:
    """Side-by-side probability comparison bar chart for two circuits."""
    fig = go.Figure(
        data=[
            go.Bar(
                name=label_a,
                x=["P(|0⟩)", "P(|1⟩)"],
                y=[probs_a[0] * 100.0, probs_a[1] * 100.0],
                marker_color="#38BDF8",
                text=[f"{probs_a[0]*100:.1f}%", f"{probs_a[1]*100:.1f}%"],
                textposition="outside",
                textfont=dict(color="#E2E8F0", size=11),
            ),
            go.Bar(
                name=label_b,
                x=["P(|0⟩)", "P(|1⟩)"],
                y=[probs_b[0] * 100.0, probs_b[1] * 100.0],
                marker_color="#F59E0B",
                text=[f"{probs_b[0]*100:.1f}%", f"{probs_b[1]*100:.1f}%"],
                textposition="outside",
                textfont=dict(color="#E2E8F0", size=11),
            ),
        ]
    )
    fig.update_layout(
        title=dict(text="Measurement Probability Comparison", font=dict(color="#F1F5F9", size=14), x=0.02),
        barmode="group",
        height=260,
        margin=dict(l=28, r=16, t=42, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08, x=1.0, xanchor="right", font=dict(color="#CBD5E1", size=11)),
        yaxis=dict(
            range=[0, 118],
            title="Probability (%)",
            title_font=dict(color="#94A3B8", size=11),
            tickfont=dict(color="#94A3B8", size=11),
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
        xaxis=dict(tickfont=dict(color="#F1F5F9", size=12)),
    )
    return fig


def create_phase_wheel_chart(angle_rad: float, title: str = "Phase Factor e^(iθ)") -> go.Figure:
    """Render a 2D unit circle showing a complex phase factor e^(i*angle)."""
    t = np.linspace(0, 2 * np.pi, 120)
    px = math.cos(angle_rad)
    py = math.sin(angle_rad)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.cos(t),
            y=np.sin(t),
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.35)", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, px],
            y=[0, py],
            mode="lines+markers",
            line=dict(color="#38BDF8", width=3),
            marker=dict(size=[4, 10], color=["#94A3B8", "#38BDF8"]),
            hovertemplate=f"e^(i·{math.degrees(angle_rad):.1f}°) = {px:.3f} + {py:.3f}i<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F1F5F9", size=13), x=0.02),
        height=230,
        margin=dict(l=20, r=20, t=36, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[-1.25, 1.25],
            scaleanchor="y",
            scaleratio=1,
            zerolinecolor="rgba(148, 163, 184, 0.25)",
            gridcolor="rgba(148, 163, 184, 0.1)",
            tickfont=dict(color="#94A3B8", size=10),
        ),
        yaxis=dict(
            range=[-1.25, 1.25],
            zerolinecolor="rgba(148, 163, 184, 0.25)",
            gridcolor="rgba(148, 163, 184, 0.1)",
            tickfont=dict(color="#94A3B8", size=10),
        ),
    )
    return fig
