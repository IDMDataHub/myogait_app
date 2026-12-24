"""Figures of the front / back view: each step's width, and the sway curves."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..branding import BRANDING
from .theme import apply, rgba, side_color


def step_width_bars(result: dict, dark: bool = False, height: int = 300) -> go.Figure:
    """Width of every step, in walking order, coloured by the leading foot."""
    steps = result["series"]["steps"]
    unit = "cm" if result["calibrated"] else "% of height"
    fig = go.Figure()
    order = sorted(steps, key=lambda s: s["time_s"])
    for side in ("left", "right"):
        rows = [(i + 1, s) for i, s in enumerate(order) if s["side"] == side]
        fig.add_trace(go.Bar(
            x=[i for i, _ in rows], y=[s["width"] for _, s in rows], name=side.title(),
            marker_color=side_color(side, dark), customdata=[s["time_s"] for _, s in rows],
            hovertemplate="step %{x}, %{customdata:.2f} s: %{y:.1f} " + unit + "<extra></extra>"))
    mean = result["step_width"].get("mean_cm" if result["calibrated"] else "mean_pct_height")
    if mean is not None:
        fig.add_hline(y=mean, line=dict(color=BRANDING.accent_mark_for(dark), width=2, dash="dash"),
                      annotation_text=f"mean {mean:.1f}", annotation_position="top right")
    fig.update_xaxes(title_text="Step", dtick=1)
    fig.update_yaxes(title_text=f"Step width ({unit})")
    fig.update_layout(legend=dict(orientation="h", y=1.12), bargap=0.35)
    return apply(fig, dark, height=height)


def sway_timeline(result: dict, dark: bool = False, height: int = 380) -> go.Figure:
    """Trunk lean and pelvic obliquity against time, double support shaded."""
    series = result["series"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=["Trunk lean", "Pelvic obliquity (exploratory)"])
    time = series["time_s"]
    ends = {round(p["start_s"], 3) for p in result["passes"][1:]}
    for row, key in enumerate(("trunk_lean_deg", "pelvic_obliquity_deg"), start=1):
        x, y = [], []
        for t, v in zip(time, series[key]):
            if round(t, 3) in ends:          # do not join two passes with a line
                x.append(t)
                y.append(None)
            x.append(t)
            y.append(v)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", showlegend=False,
                                 line=dict(color=BRANDING.accent_mark_for(dark), width=2),
                                 hovertemplate="%{x:.2f} s: %{y:.1f}°<extra></extra>"),
                      row=row, col=1)
        fig.update_yaxes(title_text="°", row=row, col=1)
    for start, end in double_supports(result["events"], result["passes"]):
        fig.add_vrect(x0=start, x1=end, line_width=0, layer="below",
                      fillcolor=rgba(BRANDING.accent, 0.35))
    fig.update_xaxes(title_text="Time (s) · shaded: double support", row=2, col=1)
    return apply(fig, dark, height=height)


def double_supports(events: dict, passes: list[dict]) -> list[tuple[float, float]]:
    """Heel strike of one foot to the next toe off of the other, for shading only."""
    fps = float(events["fps"])

    def times(key):
        found = [e["time"] if e.get("time") is not None else e["frame"] / fps
                 for e in events.get(key) or []]
        return sorted(t for t in found
                      if any(p["start_s"] <= t <= p["end_s"] for p in passes))

    spans = []
    for lead, trail in (("left", "right"), ("right", "left")):
        offs = times(f"{trail}_to")
        for strike in times(f"{lead}_hs"):
            off = next((t for t in offs if t > strike), None)
            if off is not None and off - strike < 0.6:
                spans.append((strike, off))
    return sorted(spans)
