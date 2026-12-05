"""Plotly figures shared across pages. Only computed values are plotted; missing values stay missing."""

from __future__ import annotations

import math

import plotly.graph_objects as go

NEUTRAL = "#5F6B7A"
SUPPORT = "#2E8B57"
CONTRA = "#C0392B"
SERIES = ["#3366CC", "#E3872D", "#2E8B57", "#8E5EA2", "#C0392B", "#17A2B8"]


def _layout(fig: go.Figure, height: int = 380, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), font=dict(size=13),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", **kw)
    return fig


def alignment_triangle(ce: float | None, cp: float | None, ep: float | None, title: str = "") -> go.Figure:
    """Vertices: Provider claim, Expert evidence, Public evidence. Edge labels/colours show the three
    alignment scores (CE, CP in [-1, 1]; EP in [-1, 1] as 1-|CE-CP|). Missing edges are dashed grey."""
    pts = {"Provider claims": (0.5, math.sqrt(3) / 2), "Expert evidence": (0.0, 0.0), "Public evidence": (1.0, 0.0)}
    edges = [("Provider claims", "Expert evidence", ce, "Claim–Expert"),
             ("Provider claims", "Public evidence", cp, "Claim–Public"),
             ("Expert evidence", "Public evidence", ep, "Expert–Public")]
    fig = go.Figure()
    for a, b, v, name in edges:
        (x0, y0), (x1, y1) = pts[a], pts[b]
        if v is None:
            color, dash, width, txt = "#B8C0CA", "dash", 2, f"{name}: no evidence"
        else:
            color = SUPPORT if v > 0.2 else CONTRA if v < -0.2 else "#D4A017"
            dash, width, txt = "solid", 3 + 5 * abs(v), f"{name}: {v:+.2f}"
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=color, width=width, dash=dash),
                                 hoverinfo="text", text=txt, showlegend=False))
        fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=txt, showarrow=False, bgcolor="white",
                           font=dict(size=12, color=color if v is not None else NEUTRAL))
    fig.add_trace(go.Scatter(x=[p[0] for p in pts.values()], y=[p[1] for p in pts.values()], mode="markers+text",
                             marker=dict(size=18, color="#2B3440"), text=list(pts), textposition=["top center",
                             "bottom center", "bottom center"], hoverinfo="skip", showlegend=False))
    fig.update_xaxes(visible=False, range=[-0.25, 1.25])
    fig.update_yaxes(visible=False, range=[-0.2, 1.05], scaleanchor="x")
    return _layout(fig, 360, title=title)


def heatmap(df, index: str, columns: str, values: str, title: str = "", zmin=-1, zmax=1) -> go.Figure:
    pv = df.pivot_table(index=index, columns=columns, values=values, aggfunc="mean")
    text = [[("—" if v != v else f"{v:+.2f}") for v in row] for row in pv.values]
    fig = go.Figure(go.Heatmap(z=pv.values, x=list(pv.columns), y=list(pv.index), zmin=zmin, zmax=zmax,
                               colorscale=[[0, CONTRA], [0.5, "#F5F5F5"], [1, SUPPORT]], text=text,
                               texttemplate="%{text}", hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>",
                               colorbar=dict(title="score")))
    return _layout(fig, 120 + 36 * len(pv.index), title=title)


def bar(x, y, title: str = "", color: str = "#3366CC", horizontal: bool = False, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Bar(x=y if horizontal else x, y=x if horizontal else y, marker_color=color,
                           orientation="h" if horizontal else "v"))
    return _layout(fig, height, title=title)


def score_breakdown(factors: list[dict], title: str = "") -> go.Figure:
    fig = go.Figure()
    for i, f in enumerate(factors):
        fig.add_trace(go.Bar(y=["score"], x=[f["contribution"]], name=f["factor"].replace("_", " "), orientation="h",
                             marker=dict(color=SERIES[i % len(SERIES)], pattern_shape="/" if f["missing"] else ""),
                             hovertemplate=f"{f['factor']}: weight {f['weight']:.2f} × score {f['score']:.2f}"
                                           f"{' (missing → prior)' if f['missing'] else ''}<extra></extra>"))
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.4))
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(visible=False)
    return _layout(fig, 170, title=title)
