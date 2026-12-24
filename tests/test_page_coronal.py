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


def _video(tmp_path):
    path = tmp_path / "walk.mp4"
    path.write_bytes(b"x")
    return path


def _run(monkeypatch, tmp_path, data, *, video=True, answer=None, begin="corrected",
         needs="myogait.coronal"):
    pytest.importorskip("streamlit")
    pytest.importorskip(needs)
    from streamlit.testing.v1 import AppTest

    from myogait_app.ui import page_coronal, state, step_annotator

    seen = {}

    def fake(strip, events, **kwargs):
        seen.update(kwargs, events=events)
        return answer(events, kwargs) if answer else None

    monkeypatch.setattr(step_annotator, "step_annotator", fake)
    monkeypatch.setattr(page_coronal.an, "build_strip", lambda d, v: _strip(d))
    path = _video(tmp_path)
    app = AppTest.from_file(str(APP_PY), default_timeout=90)
    app.session_state[state.K_SOURCE] = state.Source(
        kind="video" if video else "json", name="walk.mp4 [sapiens2]", data=data,
        key="coronal-fixture", model="sapiens2", path=path)
    app.session_state["nav_page"] = "Analysis"
    app.session_state["analysis_scope"] = "Front / back view"
    app.run()
    assert not app.exception
    if begin and any(b.key == f"cor_begin_{begin}" for b in app.button):
        assert not seen                 # nothing automatic before the choice
        app.button(key=f"cor_begin_{begin}").click().run()
        assert not app.exception
    return app, seen


def _table(app):
    """The table holding every parameter."""
    return next(d.value for d in app.dataframe if "Parameter" in d.value and "Group" in d.value)


def _has(app, key) -> bool:
    return any(b.key == key for b in app.button)


def _texts(app) -> str:
    return "\n".join(str(e.value) for kind in ("info", "warning", "error", "caption", "markdown")
                     for e in getattr(app, kind))


def _save(change=lambda events: events, seen=False):
    def answer(events, kwargs):
        value = change(events)
        return {"token": kwargs["token"], "save_id": repr(value), "seen": seen, "events": value}
    return answer


def _by_hand(events=None, shift=0):
    """A plausible annotation of ``_walk``."""
    out = {}
    for side, delay in (("left", 0.0), ("right", STRIDE / 2)):
        for kind, share in (("hs", 0.0), ("to", 0.6)):
            times = [delay + (k + share) * STRIDE for k in range(1, 6)]
            out[f"{side}_{kind}"] = [{"frame": round(t * FPS) + shift, "source": "manual",
                                      "checked": True} for t in times]
    return out


def test_automatic_events_are_proposed(monkeypatch, tmp_path):
    app, seen = _run(monkeypatch, tmp_path, _walk())
    assert all(len(seen["events"][k]) >= 3 for k in seen["events"])
    assert seen["passes"] and seen["seen"]
    assert "Save and compute" in _texts(app)


def test_saving_unchanged_events_changes_no_result(monkeypatch, tmp_path):
    app, _ = _run(monkeypatch, tmp_path, _walk(), answer=_save())
    table = _table(app)
    assert len(table) == 16
    assert (table["Difference"].dropna() == 0).all()


def test_result_is_what_analyze_coronal_gives(monkeypatch, tmp_path):
    analyze_coronal = pytest.importorskip("myogait.coronal").analyze_coronal
    from myogait_app import annotation as an

    data = _walk()
    app, _ = _run(monkeypatch, tmp_path, data, answer=_save(lambda e: _by_hand()))
    direct = an.parameter_rows(analyze_coronal(
        data, events={k: [{"time": e["frame"] / FPS} for e in v]
                      for k, v in _by_hand().items()}))
    np.testing.assert_allclose(_table(app)["Annotated"].astype(float),
                               [np.nan if r["value"] is None else r["value"] for r in direct])


def test_blank_annotation_stays_blind_until_the_reveal(monkeypatch, tmp_path):
    given = {"shift": 0}
    app, seen = _run(monkeypatch, tmp_path, _walk(), begin="blank",
                     answer=_save(lambda e: _by_hand(shift=given["shift"])))
    work = app.session_state["cor_work_coronal-fixture"]
    assert not seen["seen"]
    assert work["annotation"]["blind"] and work["annotation"]["mode"] == "blank"
    assert "Automatic" not in _table(app)
    assert not any("Matched" in d.value for d in app.dataframe)
    app.button(key="cor_reveal").click().run()
    assert not app.exception
    assert "Automatic" in _table(app)
    assert any("Matched" in d.value for d in app.dataframe)
    # nothing changed since: the annotation is still independent
    assert app.session_state["cor_work_coronal-fixture"]["annotation"]["blind"]
    given["shift"] = 1
    app.run()
    assert not app.session_state["cor_work_coronal-fixture"]["annotation"]["blind"]


def test_not_blind_when_the_browser_showed_the_detection_before(monkeypatch, tmp_path):
    app, _ = _run(monkeypatch, tmp_path, _walk(), begin="blank",
                  answer=_save(lambda e: _by_hand(), seen=True))
    assert not app.session_state["cor_work_coronal-fixture"]["annotation"]["blind"]


def test_heel_strikes_only_still_gives_step_width(monkeypatch, tmp_path):
    def strikes(events):
        return {k: v if k.endswith("hs") else [] for k, v in _by_hand().items()}

    app, _ = _run(monkeypatch, tmp_path, _walk(), answer=_save(strikes))
    assert len([w for w in app.warning if "toe off" in str(w.value)]) == 1
    values = {m.label: m.value for m in app.metric}
    assert values["Double support"] == "–"
    assert values["Step width, % of height"] != "–"


def test_resuming_restores_annotator_and_mode(monkeypatch, tmp_path):
    from myogait_app import annotation as an

    data = _walk()
    data["coronal_annotation"] = an.make_annotation(
        _by_hand(), video="walk.mp4", recording=an.video_fingerprint(_video(tmp_path)), fps=FPS,
        n_frames=len(data["frames"]), rater="JX", mode="blank", blind=True)
    app, seen = _run(monkeypatch, tmp_path, data, begin="held")
    annotation = app.session_state["cor_work_coronal-fixture"]["annotation"]
    assert (annotation["rater"], annotation["mode"], annotation["blind"]) == ("JX", "blank", True)
    assert [e["frame"] for e in seen["events"]["left_hs"]] == [
        e["frame"] for e in _by_hand()["left_hs"]]


def test_annotation_of_another_video_needs_a_confirmation(monkeypatch, tmp_path):
    from myogait_app import annotation as an

    data = _walk()
    data["coronal_annotation"] = an.make_annotation(
        _by_hand(), video="other.mp4", recording="0123", fps=FPS, n_frames=240)
    app, seen = _run(monkeypatch, tmp_path, data, begin="held")
    assert "made on another video (other.mp4)" in _texts(app)
    assert not seen


def test_cohort_and_general_export(monkeypatch, tmp_path):
    from myogait_app.ui import page_coronal

    app, _ = _run(monkeypatch, tmp_path, _walk(), answer=_save(lambda e: _by_hand()))
    app.button(key="cor_cohort_add").click().run()
    assert not app.exception
    assert len(app.session_state[page_coronal.K_COHORT]) == 1
    assert not _has(app, "cor_cohort_add")
    app.button(key="cor_cohort_clear").click().run()
    assert not app.exception and not app.session_state[page_coronal.K_COHORT]


def test_start_over_goes_back_to_the_choice(monkeypatch, tmp_path):
    app, _ = _run(monkeypatch, tmp_path, _walk())
    app.button(key="cor_restart").click().run()
    assert not app.exception
    assert _has(app, "cor_begin_blank")


def test_trial_explorer_points_to_this_view(monkeypatch, tmp_path):
    app, _ = _run(monkeypatch, tmp_path, _walk(), begin=None)
    app.session_state["analysis_scope"] = "Trial Explorer"
    app.run()
    assert "not valid here" in _texts(app)
    app.button(key="to_coronal").click().run()
    assert not app.exception
    assert app.session_state["analysis_scope"] == "Front / back view"


@pytest.mark.parametrize("compared, height", [(True, 1.7), (False, None)])
def test_pdf_report(tmp_path, compared, height):
    pytest.importorskip("matplotlib")
    coronal = pytest.importorskip("myogait.coronal")
    from myogait_app import annotation as an
    from myogait_app.coronal_report import render_coronal_report

    data = _walk()
    auto = coronal.analyze_coronal(data, height_m=height)
    events = an.clean_events(_by_hand(), FPS)
    result = coronal.analyze_coronal(data, height_m=height, events=events)
    note = an.make_annotation(events, video="walk.mp4", recording="1", fps=FPS, n_frames=240)
    out = tmp_path / "r.pdf"
    render_coronal_report(out, note, result, auto if compared else None)
    assert out.read_bytes()[:5] == b"%PDF-"

    from io import BytesIO

    memory = BytesIO()                  # what the page's download button uses
    render_coronal_report(memory, note, result, auto if compared else None)
    assert memory.getvalue()[:5] == b"%PDF-" and len(memory.getvalue()) > 5000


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
    app, seen = _run(monkeypatch, tmp_path, _walk(), needs="myogait")
    assert "cannot analyse front and back views yet" in _texts(app)
    assert not seen
