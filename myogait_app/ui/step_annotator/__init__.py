"""Frame-by-frame step annotator: a small static Streamlit component.

The one hand-written front end in this app (see PRODUCT.md): stepping through
a video needs an answer within one frame, which a server rerun cannot give.
Plain HTML and JavaScript, no build step, nothing loaded from the network.

It keeps its own state and returns to Python only when Save is pressed:
``{"token", "save_id", "events": {"left_hs": [{"frame", "source", "checked"}]}}``.
"""

from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component(
    "myogait_step_annotator", path=str(Path(__file__).resolve().parent))


def step_annotator(strip, events: dict, *, token: str, fps: float, passes: list,
                   colors: dict, key: str) -> dict | None:
    """Show *strip* with *events*. A new *token* discards the browser's state."""
    return _component(
        blob=strip.blob, offsets=strip.offsets, first=strip.first, count=strip.count,
        body_size=list(strip.body_size), feet_size=list(strip.feet_size),
        feet=strip.feet, events=events, token=token, fps=fps, passes=passes,
        colors=colors, key=key, default=None)
