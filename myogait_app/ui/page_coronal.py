"""Front / back view -- steps, checked by hand, and the coronal parameters.

myogait detects heel strikes and toe offs in a front or back view, but on a
patient a heel strike may be invisible and a toe off missed. Here the user
steps through the video, corrects the proposals or starts from nothing, and
reads what that changes in step width, double support, trunk sway and pelvic
obliquity. Every number comes from ``myogait.analyze_coronal``.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from .. import annotation as an
from ..branding import BRANDING
from ..runtime import get_runtime
from ..storage import store_uploaded_file
from . import state
from .components import empty_state, source_loader

_VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "m4v"]
_CORRECT = "Correct the automatic detection"
_BLANK = "Start from nothing"
_MODES = {_CORRECT: "corrected", _BLANK: "blank"}


def render() -> None:
    runtime = get_runtime()
    if not runtime.has("coronal"):
        empty_state("The installed myogait cannot analyse front and back views yet.",
                    runtime.missing_feature_hint("coronal"))
        return
    source = state.get_source()
    if source is None:
        source_loader("No recording loaded.",
                      "Load the extraction of a video filmed from the front or the back.",
                      slot="coronal")
        return
    if source.is_c3d:
        empty_state("This view reads videos, not C3D files.",
                    "Load the extraction of a front or back video.")
        return
    _page(source)


@st.fragment
def _page(source: state.Source) -> None:
    from myogait.coronal import is_coronal_view

    try:
        coronal = is_coronal_view(source.data)
    except (ValueError, KeyError):
        empty_state("Shoulders, hips and feet are not tracked in this recording.",
                    "Extract the video again, with a Sapiens 2 model if possible.")
        return
    if not coronal:
        st.warning("This recording looks filmed from the side. Step width, trunk sway "
                   "and pelvic obliquity cannot be measured in that view; use "
                   "Trial Explorer instead.")
        if not st.checkbox("It is filmed from the front or the back, continue",
                           key=f"cor_force_{source.key}"):
            return

    video = _video(source)
    if video is None:
        return
    strip = _strip(source, video)
    if strip is None:
        return

    columns = st.columns([3, 2, 2])
    choice = columns[0].radio(
        "Annotation", list(_MODES), key=f"cor_mode_{source.key}",
        help="Starting from nothing hides the automatic events until you save: use it "
             "to compare manual and automatic events without being influenced.")
    mode = _MODES[choice]
    known = (state.get_config().subject.height_m
             or (source.data.get("subject") or {}).get("height_m"))
    height = columns[1].number_input(
        "Height of the person (m)", min_value=0.5, max_value=2.5, step=0.01,
        value=float(known) if known else None, placeholder="optional",
        key=f"cor_height_{source.key}",
        help="Gives lengths in centimetres. Without it they are in % of height.")
    rater = columns[2].text_input("Annotator", key="cor_rater",
                                  placeholder="initials", max_chars=40)

    auto, problem = _analyse(source, height, None)
    fps = float(auto["events"]["fps"]) if auto else source.fps
    auto_events = an.clean_events(auto["events"] if auto else None, fps)
    if problem:
        st.warning(f"The automatic analysis failed: {problem} You can still annotate "
                   "the steps and download them.")

    # one annotation per recording and mode
    slot = f"cor_saved_{source.key}_{mode}"
    saved = st.session_state.get(slot)
    revision = _reload(source, strip, fps, slot)
    if revision:
        saved = st.session_state.get(slot)
    start = saved["events"] if saved else auto_events if mode == "corrected" else {}

    from .step_annotator import step_annotator

    token = f"{source.key}-{mode}-{st.session_state.get(slot + '_rev', '')}"
    value = step_annotator(
        strip, an.clean_events(start, fps), token=token, fps=fps,
        passes=[[round(p[k] * fps) - strip.first for k in ("start_s", "end_s")]
                for p in (auto["passes"] if auto else [])],
        colors={"left": BRANDING.color_for_side("left"),
                "right": BRANDING.color_for_side("right"),
                "paper": BRANDING.surface_light, "panel": BRANDING.surface_light_secondary,
                "ink": BRANDING.ink_light, "muted": BRANDING.ink_muted_light,
                "line": BRANDING.border_light, "accent": BRANDING.accent,
                "mark": BRANDING.accent_mark, "red": BRANDING.primary_red},
        key=f"cor_annotator_{source.key}")
    if value and value.get("token") == token and value["save_id"] != st.session_state.get("cor_save_id"):
        st.session_state["cor_save_id"] = value["save_id"]
        saved = st.session_state[slot] = {"events": an.clean_events(value["events"], fps)}
    if auto:
        st.caption("The lighter part of the timeline is the straight walking that is "
                   "analysed; events outside it are kept in the files but not used.")
    if not saved:
        st.info("Check the steps above, then press **Save and compute**.")
        return

    annotation = an.make_annotation(
        saved["events"], video=source.name, fps=fps,
        n_frames=int((source.data.get("meta") or {}).get("n_frames") or strip.count),
        rater=rater.strip(), mode=mode)
    _results(source, annotation, auto, auto_events, height)


# ── Inputs ───────────────────────────────────────────────────────────


def _video(source: state.Source) -> Path | None:
    """The source video: still on disk, or given again by the user."""
    if source.kind == "video" and source.path and Path(source.path).is_file():
        return Path(source.path)
    st.info("The video itself is needed to look at the steps. Give the file this "
            "recording was extracted from; it stays on this machine.")
    uploaded = st.file_uploader("Video", type=_VIDEO_TYPES, key=f"cor_video_{source.key}")
    if uploaded is None:
        return None
    key = f"cor_video_path_{source.key}"
    stored = st.session_state.get(key)
    if stored is None or stored[0] != uploaded.file_id or not Path(stored[1]).is_file():
        stored = (uploaded.file_id,
                  store_uploaded_file(state.workspace(), uploaded, uploaded.name))
        st.session_state[key] = stored
    return Path(stored[1])


def _strip(source: state.Source, video: Path) -> an.FrameStrip | None:
    """Pictures of the current recording; only one recording is kept."""
    key = (source.key, str(video), video.stat().st_mtime_ns)
    held = st.session_state.get("cor_strip")
    if held is None or held[0] != key:
        try:
            with st.spinner("Preparing the pictures..."):
                held = (key, an.build_strip(source.data, video))
        except (ValueError, KeyError) as exc:
            st.error(str(exc) if isinstance(exc, ValueError)
                     else "The size of the video is missing from this recording.")
            return None
        st.session_state["cor_strip"] = held
    return held[1]


def _reload(source: state.Source, strip: an.FrameStrip, fps: float, slot: str) -> bool:
    """Resume from a downloaded annotation file. True when one was just read."""
    with st.expander("Resume from an annotation file"):
        uploaded = st.file_uploader("Annotation file (JSON)", type=["json"],
                                    key=f"cor_resume_{slot}")
    if uploaded is None:
        return False
    raw = uploaded.getvalue()
    revision = hashlib.sha256(raw).hexdigest()[:12] + uploaded.file_id[:8]
    if st.session_state.get(slot + "_rev") == revision:
        return False
    try:
        loaded = an.loads(raw, fps=fps, first=strip.first,
                          last=strip.first + strip.count - 1)
    except ValueError as exc:
        st.error(str(exc))
        return False
    st.session_state[slot] = {"events": loaded["events"]}
    st.session_state[slot + "_rev"] = revision
    return True


def _analyse(source: state.Source, height, events) -> tuple[dict | None, str]:
    """``analyze_coronal``, remembered for the last few inputs."""
    from myogait import analyze_coronal

    memo = st.session_state.setdefault("cor_results", {})
    key = (source.key, height, repr(events))
    if key not in memo:
        try:
            memo[key] = (analyze_coronal(source.data, height_m=height, events=events), "")
        except ValueError as exc:
            memo[key] = (None, str(exc))
        while len(memo) > 8:
            memo.pop(next(iter(memo)))
    return memo[key]


# ── Results ──────────────────────────────────────────────────────────


def _results(source, annotation, auto, auto_events, height) -> None:
    events = annotation["events"]
    for text in an.order_warnings(events):
        st.warning(text)
    result, problem = _analyse(source, height, events) if auto else (None, "")
    if problem:
        st.error(f"The parameters could not be computed: {problem}")

    st.subheader("What the annotation changes")
    if result:
        table = _table(auto, result)
        st.dataframe(
            table, hide_index=True, use_container_width=True, key="cor_table",
            height=36 * (len(table) + 1) + 2,
            column_config={c: st.column_config.NumberColumn(format="%.4g")
                           for c in ("Automatic", "Annotated", "Difference")})
        # the automatic run and the annotated one share most of their remarks
        for text in result["warnings"]:
            st.caption(f"⚠ {text}")
    if auto:
        st.markdown("**Annotated against automatic events**")
        st.dataframe(pd.DataFrame(an.compare_events(auto_events, events)).rename(columns={
            "event": "Event", "matched": "Matched", "added": "Added", "removed": "Removed",
            "median_ms": "Median difference (ms)", "max_abs_ms": "Largest difference (ms)"}),
            hide_index=True, use_container_width=True, key="cor_events_table")
        if annotation["mode"] == "corrected":
            unchecked = sum(not e["checked"] for k in an.EVENT_KEYS for e in events[k])
            st.caption(
                (f"{unchecked} automatic event(s) were kept without being checked. "
                 if unchecked else "")
                + "Events you left in place count as identical, so this table is not a "
                  "measure of accuracy. For that, annotate with “Start from nothing”.")

    stem = Path(source.name.split(" [")[0]).stem or "recording"
    columns = st.columns(3)
    columns[0].download_button("Annotations (JSON)", an.dumps(annotation),
                               f"{stem}_steps.json", "application/json", key="cor_dl_json")
    columns[1].download_button("Annotations (CSV)", an.events_csv(annotation),
                               f"{stem}_steps.csv", "text/csv", key="cor_dl_csv")
    if result:
        columns[2].download_button("Parameters (CSV)", _results_csv(annotation, auto, result, height),
                                   f"{stem}_coronal.csv", "text/csv", key="cor_dl_results")
    st.caption("Nothing is kept on the server: download the JSON file to resume later.")


def _table(auto: dict, result: dict) -> pd.DataFrame:
    rows = []
    for a, b in zip(an.parameter_rows(auto), an.parameter_rows(result)):
        both = a["value"] is not None and b["value"] is not None
        rows.append({"Group": b["group"], "Parameter": b["parameter"], "Unit": b["unit"],
                     "Automatic": a["value"], "Annotated": b["value"],
                     "Difference": round(b["value"] - a["value"], 2) if both else None})
    table = pd.DataFrame(rows)
    for column in ("Automatic", "Annotated", "Difference"):
        table[column] = pd.to_numeric(table[column])
    return table


def _results_csv(annotation: dict, auto: dict, result: dict, height) -> bytes:
    from myogait import __version__

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["video", "annotator", "mode", "view", "height_m", "myogait",
                     "group", "parameter", "unit", "automatic", "annotated"])
    head = [annotation["video"], annotation["rater"], annotation["mode"], result["view"],
            height or "", __version__]
    for a, b in zip(an.parameter_rows(auto), an.parameter_rows(result)):
        writer.writerow(head + [b["group"], b["parameter"], b["unit"], a["value"], b["value"]])
    return out.getvalue().encode("utf-8")
