"""Frame-by-frame step annotator: a small static Streamlit component.

The one hand-written front end in this app (see PRODUCT.md): stepping through
a video needs an answer within one frame, which a server rerun cannot give.
Plain HTML and JavaScript, no build step, nothing loaded from the network.

It keeps its own state, also through a page change or a browser refresh (in the
tab's own storage: frame numbers only), and returns to Python when Save is
pressed: ``{"token", "save_id", "seen", "events": {"left_hs": [{"frame", ...}]}}``.
"""

from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component(
    "myogait_step_annotator", path=str(Path(__file__).resolve().parent))


def step_annotator(strip, events: dict, *, token: str, recording: str, mode: str,
                   fresh: bool, saved: bool, seen: bool, fps: float, passes: list,
                   colors: dict, key: str) -> dict | None:
    """Show *strip* with *events*.

    A new *token* reloads *events*, unless this browser tab holds newer work on
    the same *recording* and *mode*; *fresh* discards that work. *seen* says
    the automatic detection has been displayed; the browser remembers it.
    """
    return _component(
        blob=strip.blob, offsets=strip.offsets, first=strip.first, count=strip.count,
        body_size=list(strip.body_size), feet_size=list(strip.feet_size),
        feet=strip.feet, events=events, token=token, recording=recording, mode=mode,
        fresh=fresh, saved=saved, seen=seen, fps=fps, passes=passes,
        colors=colors, key=key, default=None)
