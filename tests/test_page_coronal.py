"""Analysis -> Front / back view, driven without a browser."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

APP_PY = Path(__file__).resolve().parents[1] / "app.py"
FPS, STRIDE, W, H = 30.0, 1.1, 1000, 1000


def _walk(side_view=False, seconds=8.0) -> dict:
    """A front view at constant distance: alternating steps, feet lifted in swing."""
    frames = []
    for i in range(int(seconds * FPS)):
        t, lm = i / FPS, {}
        for side, sign, delay in (("LEFT", 1, 0.0), ("RIGHT", -1, STRIDE / 2)):
            phase = ((t - delay) / STRIDE) % 1.0
            swing = max(0.0, (phase - 0.6) / 0.4)
            lift = 0.04 * np.sin(np.pi * swing)
            tilt = 0.02 * np.sin(2 * np.pi * swing)
            x = 0.5 + sign * 0.03
            if side_view:
                x += 0.15 * np.cos(2 * np.pi * phase)
            wide = 0.2 if side_view else 1.0
            for name, dx, y in (
                    ("SHOULDER", 0.09, 0.30), ("HIP", 0.05, 0.52), ("KNEE", 0.04, 0.66),
                    ("ANKLE", 0.0, 0.80 - lift), ("HEEL", 0.0, 0.82 - lift + tilt),
                    ("FOOT_INDEX", 0.01, 0.85 - lift - tilt)):
                base = 0.5 if name in ("SHOULDER", "HIP") else x
                lm[f"{side}_{name}"] = {"x": base + sign * dx * wide, "y": y,
                                        "visibility": 1.0}
        lm["NOSE"] = {"x": 0.5, "y": 0.22, "visibility": 1.0}
        frames.append({"frame_idx": i, "landmarks": lm, "confidence": 1.0})
    return {"meta": {"source": "video", "fps": FPS, "width": W, "height": H,
                     "n_frames": len(frames)},
            "extraction": {"model": "sapiens2", "was_flipped": False}, "frames": frames}


def _strip(data):
    from myogait_app.annotation import FrameStrip

    n = len(data["frames"])
    return FrameStrip(0, n, b"", [0] * (2 * n + 1), (300, 480), (640, 480), [None] * n)


def _run(monkeypatch, tmp_path, data, *, video=True, answer=None):
    pytest.importorskip("streamlit")
    pytest.importorskip("myogait.coronal")
    from streamlit.testing.v1 import AppTest

    from myogait_app.ui import page_coronal, state, step_annotator

    seen = {}

    def fake(strip, events, **kwargs):
        seen.update(kwargs, events=events)
        return answer(events, kwargs) if answer else None

    monkeypatch.setattr(step_annotator, "step_annotator", fake)
    monkeypatch.setattr(page_coronal.an, "build_strip", lambda d, v: _strip(d))
    path = tmp_path / "walk.mp4"
    path.write_bytes(b"x")
    app = AppTest.from_file(str(APP_PY), default_timeout=90)
    app.session_state[state.K_SOURCE] = state.Source(
        kind="video" if video else "json", name="walk.mp4 [sapiens2]", data=data,
        key="coronal-fixture", model="sapiens2", path=path)
    app.session_state["nav_page"] = "Analysis"
    app.session_state["analysis_scope"] = "Front / back view"
    app.run()
    assert not app.exception
    return app, seen


def _texts(app) -> str:
    return "\n".join(str(e.value) for kind in ("info", "warning", "error", "caption", "markdown")
                     for e in getattr(app, kind))


def _save(change=lambda events: events):
    def answer(events, kwargs):
        return {"token": kwargs["token"], "save_id": "1", "events": change(events)}
    return answer


def test_automatic_events_are_proposed(monkeypatch, tmp_path):
    app, seen = _run(monkeypatch, tmp_path, _walk())
    assert all(len(seen["events"][k]) >= 3 for k in seen["events"])
    assert seen["passes"]
    assert "Save and compute" in _texts(app)


def test_saving_unchanged_events_changes_no_result(monkeypatch, tmp_path):
    app, _ = _run(monkeypatch, tmp_path, _walk(), answer=_save())
    table = app.dataframe[0].value
    assert len(table) == 16
    assert (table["Difference"].dropna() == 0).all()


def test_result_is_what_analyze_coronal_gives(monkeypatch, tmp_path):
    from myogait.coronal import analyze_coronal

    from myogait_app import annotation as an

    given = {}

    def later(events):
        given["events"] = {
            k: [{"frame": e["frame"] + (2 if k.endswith("to") else 0), "source": "manual",
                 "checked": True} for e in v] for k, v in events.items()}
        return given["events"]

    data = _walk()
    app, _ = _run(monkeypatch, tmp_path, data, answer=_save(later))
    direct = an.parameter_rows(analyze_coronal(
        data, events={k: [{"time": e["frame"] / FPS} for e in v]
                      for k, v in given["events"].items()}))
    table = app.dataframe[0].value
    np.testing.assert_allclose(table["Annotated"].astype(float),
                               [np.nan if r["value"] is None else r["value"] for r in direct])
    support = table[table["Parameter"] == "Mean duration"]["Difference"].iloc[0]
    assert support > 30


def test_blank_mode_never_shows_the_automatic_result_first(monkeypatch, tmp_path):
    app, seen = _run(monkeypatch, tmp_path, _walk())
    app.radio(key="cor_mode_coronal-fixture").set_value("Start from nothing").run()
    assert not app.exception
    assert all(v == [] for v in seen["events"].values())
    assert not app.dataframe


def test_side_view_is_not_analysed(monkeypatch, tmp_path):
    app, seen = _run(monkeypatch, tmp_path, _walk(side_view=True))
    assert "filmed from the side" in _texts(app)
    assert not seen


def test_recording_without_its_video_asks_for_it(monkeypatch, tmp_path):
    app, seen = _run(monkeypatch, tmp_path, _walk(), video=False)
    assert "The video itself is needed" in _texts(app)
    assert not seen


def test_old_myogait_says_why(monkeypatch, tmp_path):
    from dataclasses import replace

    from myogait_app.ui import page_coronal

    runtime = page_coronal.get_runtime()
    monkeypatch.setattr(page_coronal, "get_runtime", lambda: replace(
        runtime, features=runtime.features - {"coronal"}))
    app, seen = _run(monkeypatch, tmp_path, _walk())
    assert "cannot analyse front and back views yet" in _texts(app)
    assert not seen
