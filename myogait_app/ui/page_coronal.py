"""Front / back view -- steps, checked by hand, and the coronal parameters.

myogait detects heel strikes and toe offs in a front or back view, but on a
patient a heel strike may be invisible and a toe off missed. Here the user
steps through the video, corrects the proposals or starts from nothing, and
reads step width, double support, trunk sway and pelvic obliquity. Every
number comes from ``myogait.analyze_coronal``.

One annotation per recording lives in the session (``cor_work_<source>``):
how it started, its saved events, and whether its author had seen the
automatic detection, which decides if it may serve to judge that detection.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitAPIException

from .. import annotation as an
from ..branding import BRANDING
from ..charts.coronal import step_width_bars, sway_timeline
from ..runtime import get_runtime
from ..settings import SETTINGS
from ..storage import store_uploaded_file
from . import state
from .components import chart, empty_state, restart_figures, source_loader

_VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "m4v"]
K_COHORT = "cor_cohort"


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
    elif source.is_c3d:
        empty_state("This view reads videos, not C3D files.",
                    "Load the extraction of a front or back video.")
    else:
        _page(source)
        return
    _cohort()


def _rerun() -> None:
    """Rerun this view only; the whole page when it is not running on its own."""
    try:
        st.rerun(scope="fragment")
    except StreamlitAPIException:
        st.rerun()


def is_coronal(source: state.Source | None) -> bool:
    """True when *source* is a video seen from the front or the back."""
    if source is None or source.is_c3d or not get_runtime().has("coronal"):
        return False
    from myogait.coronal import is_coronal_view

    try:
        return is_coronal_view(source.data)
    except Exception:       # a guess about the camera must never block a page
        return False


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
    strip = _strip(source, video) if video else None
    if strip is None:
        return
    recording = strip.recording
    work = st.session_state.setdefault(f"cor_work_{source.key}", {
        "mode": None, "events": None, "blind": False, "seen": False, "fresh": False,
        "round": 0, "tag": ""})
    fps = float((source.data.get("meta") or {}).get("fps") or 30.0)
    if work["mode"] is None:
        _choose(source, strip, recording, work, fps)
        _cohort()
        return

    height, rater = _settings(source, work)
    auto, problem = _analyse(source, height, None)
    if auto:
        fps = float(auto["events"]["fps"])
    auto_events = an.clean_events(auto["events"] if auto else None, fps)
    if problem:
        st.warning(f"The automatic analysis failed: {problem} You can still annotate "
                   "the steps and download them.")
    if work["mode"] == "corrected":
        work["seen"] = True

    _annotator(source, strip, recording, work, auto, auto_events, fps)
    if work["events"] is None:
        st.info("Check the steps above, then press **Save and compute**.")
    else:
        from .sidebar import K_STUDY_EDIT

        annotation = an.make_annotation(
            work["events"], video=source.name, recording=recording, fps=fps,
            n_frames=int((source.data.get("meta") or {}).get("n_frames") or strip.count),
            rater=rater.strip(), mode=work["mode"], blind=work["blind"],
            study=st.session_state.get(K_STUDY_EDIT) or source.data.get("study"))
        # read by the general JSON export, so that the work travels with the pivot
        work["annotation"] = annotation
        _results(source, annotation, work, auto, auto_events, height)
    _cohort()


# ── Inputs ───────────────────────────────────────────────────────────


def _video(source: state.Source) -> Path | None:
    """The source video: still on disk, or given again by the user."""
    if source.kind == "video" and source.path and Path(source.path).is_file():
        return Path(source.path)
    st.info("The video itself is needed to look at the steps. Give the file this "
            "recording was extracted from. It is sent to the computer running this app, "
            f"and deleted from it after {SETTINGS.retention_hours} h, the next time the "
            "app is used.")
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
    held = st.session_state.get(state.K_STRIP)
    if held is None or held[0] != key:
        st.session_state.pop(state.K_STRIP, None)
        try:
            with st.spinner("Preparing the pictures..."):
                strip = an.build_strip(source.data, video)
                strip.recording = an.video_fingerprint(video)
        except (ValueError, KeyError) as exc:
            st.error(str(exc) if isinstance(exc, ValueError)
                     else "The size of the video is missing from this recording.")
            return None
        held = st.session_state[state.K_STRIP] = (key, strip)
    return held[1]


def _begin(work: dict, mode: str, *, tag: str = "", events=None, blind=False) -> None:
    """Start an annotation; anything held for this recording is replaced."""
    work["round"] += 1
    work.update(mode=mode, events=events, blind=blind, tag=tag or f"{mode}-{work['round']}",
                fresh=bool(tag) or work["round"] > 1)
    work.pop("annotation", None)


def _choose(source, strip, recording, work, fps) -> None:
    """How to annotate. Asked before anything automatic is shown."""
    st.markdown("**How do you want to annotate the steps?**")
    left, right = st.columns(2)
    if left.button("Correct the automatic detection", type="primary",
                   use_container_width=True, key="cor_begin_corrected"):
        _begin(work, "corrected")
        _rerun()
    left.caption("Faster: heel strikes and toe offs are proposed, you check them.")
    if right.button("Start from nothing", use_container_width=True, key="cor_begin_blank"):
        _begin(work, "blank")
        _rerun()
    right.caption("To judge the automatic detection: it stays hidden until you ask for it.")

    held = source.data.get("coronal_annotation")
    if held and st.button("Resume the annotation saved with this recording",
                          key="cor_begin_held"):
        _load(an.dumps(held), strip, recording, work, fps)
    with st.expander("Resume from an annotation file"):
        uploaded = st.file_uploader("Annotation file (JSON)", type=["json"],
                                    key=f"cor_resume_{source.key}_{work['round']}")
        if uploaded is not None:
            _load(uploaded.getvalue(), strip, recording, work, fps)


def _load(raw: bytes, strip, recording, work, fps) -> None:
    limits = dict(fps=fps, first=strip.first, last=strip.first + strip.count - 1)
    try:
        loaded = an.loads(raw, recording=recording, **limits)
    except an.OtherRecording as exc:
        st.error(f"{exc} Its steps would be wrong here.")
        if not st.checkbox("It is the same walk (for example the same video, converted): "
                           "use it", key=f"cor_same_{hashlib.sha256(raw).hexdigest()[:12]}"):
            return
        loaded = an.loads(raw, **limits)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.session_state["cor_rater"] = loaded["rater"]
    _begin(work, loaded["mode"], tag=hashlib.sha256(raw).hexdigest()[:12] + f"-{work['round']}",
           events=loaded["events"], blind=loaded["blind"])
    _rerun()


def _settings(source, work) -> tuple[float | None, str]:
    known = (state.get_config().subject.height_m
             or (source.data.get("subject") or {}).get("height_m"))
    columns = st.columns([3, 2, 2, 2], vertical_alignment="bottom")
    text = {("corrected", False): "Correcting the automatic detection",
            ("blank", False): "Set by hand",
            ("blank", True): "Set by hand, without seeing the automatic detection"}
    blind_so_far = work["mode"] == "blank" and (work["blind"] or work["events"] is None
                                                and not work["seen"])
    columns[0].markdown(f"**{text[work['mode'], bool(blind_so_far)]}**")
    height = columns[1].number_input(
        "Height (m)", min_value=0.5, max_value=2.5, step=0.01,
        value=float(known) if known else None, placeholder="optional",
        # the key follows the Subject panel, so that a change there shows here
        key=f"cor_height_{source.key}_{known}",
        help="Gives lengths in centimetres. Without it they are in % of height.")
    rater = columns[2].text_input("Annotator", key="cor_rater",
                                  placeholder="initials", max_chars=40)
    with columns[3].popover("Start over", use_container_width=True):
        st.caption("The current annotation is discarded. Download it first to keep it.")
        if st.button("Discard and start over", key="cor_restart", type="primary"):
            work.update(mode=None, events=None)
            work.pop("annotation", None)
            _rerun()
    return height, rater


def _annotator(source, strip, recording, work, auto, auto_events, fps) -> None:
    from .step_annotator import step_annotator

    start = work["events"] or (auto_events if work["mode"] == "corrected" else {})
    token = f"{source.key}-{work['tag']}"
    value = step_annotator(
        strip, an.clean_events(start, fps), token=token, recording=recording,
        mode=work["mode"], fresh=work["fresh"], saved=work["events"] is not None,
        seen=work["seen"], fps=fps,
        passes=[[round(p[k] * fps) - strip.first for k in ("start_s", "end_s")]
                for p in (auto["passes"] if auto else [])],
        colors={"left": BRANDING.color_for_side("left"),
                "right": BRANDING.color_for_side("right"),
                "paper": BRANDING.surface_light, "panel": BRANDING.surface_light_secondary,
                "ink": BRANDING.ink_light, "muted": BRANDING.ink_muted_light,
                "line": BRANDING.border_light, "accent": BRANDING.accent,
                "mark": BRANDING.accent_mark, "red": BRANDING.primary_red},
        key=f"cor_annotator_{source.key}")
    if not value or value.get("token") != token or value["save_id"] == work.get("save_id"):
        return
    events = an.clean_events(value["events"], fps)
    work["save_id"] = value["save_id"]
    if events != work["events"]:
        work["blind"] = (work["mode"] == "blank" and not work["seen"] and not value.get("seen")
                         and (work["events"] is None or work["blind"]))
        work["events"] = events
        # the line above the pictures was drawn before this was known
        _rerun()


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


def _results(source, annotation, work, auto, auto_events, height) -> None:
    events = annotation["events"]
    result, problem = _analyse(source, height, events) if auto else (None, "")
    shown = auto if work["seen"] else None      # what may be compared on screen

    restart_figures()
    st.subheader("Results")
    for text in an.order_warnings(events):
        st.warning(text)
    if problem:
        st.error(f"The parameters could not be computed: {problem}")
    if result:
        ignored = an.outside(events, result["passes"])
        if ignored:
            st.caption(f"{ignored} event(s) outside the straight walking are kept in the "
                       "files but not used.")
        _cards(result, shown)
        for text in result["warnings"]:
            st.caption(f"⚠ {text}")
        left, right = st.columns(2)
        with left:
            if result["series"]["steps"]:
                chart(step_width_bars(result, height=380), key="cor_fig_stepwidth")
        with right:
            chart(sway_timeline(result), key="cor_fig_coronal")
        with st.expander("All parameters"):
            _table(result, shown)

    if auto and not work["seen"]:
        st.info("The automatic detection has not been shown yet. Finish and save your "
                "annotation first: what you change afterwards is no longer independent.")
        if st.button("Show the automatic detection and compare", key="cor_reveal"):
            work["seen"] = True
            _rerun()
    elif auto:
        _agreement(annotation, auto_events)
    _downloads(source, annotation, result, shown, height)


def _cards(result: dict, auto: dict | None) -> None:
    rows, before = an.parameter_rows(result), an.parameter_rows(auto)
    find = {(r["group"], r["parameter"]): i for i, r in enumerate(rows)}
    columns, changed = st.columns(4), False
    for column, (label, group, name) in zip(columns, (
            ("Step width", "Step width", "Mean"),
            ("Double support", "Double support", "Share of the stride"),
            ("Trunk lean", "Trunk sway", "Lateral lean, range"),
            ("Pelvis (expl.)", "Pelvic obliquity (exploratory)", "Range"))):
        i = find[group, name]
        value, unit = rows[i]["value"], rows[i]["unit"]
        unit = "%" if unit.startswith("% of") else unit     # spelt out below
        space = "" if unit == "°" else " "
        delta = None
        if auto and value is not None and before[i]["value"] is not None:
            change = value - before[i]["value"]
            delta = f"{change:+.1f}" if abs(change) >= 0.05 else None
            changed = changed or delta is not None
        column.metric(label, "–" if value is None else f"{value:.1f}{space}{unit}",
                      delta, delta_color="off")
    st.caption("Mean step width" + ("" if result["calibrated"] else " in % of height")
               + ", double support in % of the stride, range of trunk lean and of pelvic "
               "obliquity (exploratory)."
               + (" Small figures: change from the automatic detection." if changed else ""))


def _table(result: dict, auto: dict | None) -> None:
    before = an.parameter_rows(auto) or [None] * 99
    rows = []
    for a, b in zip(before, an.parameter_rows(result)):
        row = {"Group": b["group"], "Parameter": b["parameter"], "Unit": b["unit"],
               "Annotated": b["value"]}
        if a is not None:
            both = a["value"] is not None and b["value"] is not None
            row |= {"Automatic": a["value"],
                    "Difference": round(b["value"] - a["value"], 2) if both else None}
        rows.append(row)
    _frame(pd.DataFrame(rows), "cor_table")


def _frame(table: pd.DataFrame, key: str) -> None:
    """A table whose missing values read as a dash, not as ``None``."""
    numbers = [c for c in table if table[c].map(
        lambda v: v is None or isinstance(v, (int, float)) and not isinstance(v, bool)).all()]
    for column in numbers:
        table[column] = pd.to_numeric(table[column])
    st.dataframe(table.style.format("{:.4g}", na_rep="–", subset=numbers),
                 hide_index=True, use_container_width=True, key=key)


def _agreement(annotation: dict, auto_events: dict) -> None:
    events = annotation["events"]
    with st.expander("Annotated against automatic events", expanded=annotation["blind"]):
        _frame(pd.DataFrame(an.compare_events(auto_events, events)).rename(columns={
            "event": "Event", "matched": "Matched", "added": "Added", "removed": "Removed",
            "median_ms": "Median difference (ms)", "max_abs_ms": "Largest difference (ms)"}),
            "cor_events_table")
        if annotation["blind"]:
            st.caption("Annotated before seeing the automatic detection: this table "
                       "measures their agreement on this recording.")
        else:
            unchecked = sum(not e["checked"] for k in an.EVENT_KEYS for e in events[k])
            st.caption(
                (f"{unchecked} automatic event(s) were kept without being checked. "
                 if unchecked else "")
                + "The automatic detection was visible while annotating, so this table is "
                  "not a measure of its accuracy. For that, start from nothing.")


def _downloads(source, annotation, result, auto, height) -> None:
    stem = Path(source.name.split(" [")[0]).stem or "recording"
    columns = st.columns(4)
    columns[0].download_button("Steps (JSON)", an.dumps(annotation),
                               f"{stem}_steps.json", "application/json", key="cor_dl_json",
                               use_container_width=True)
    columns[1].download_button("Steps (CSV)", an.events_csv(annotation),
                               f"{stem}_steps.csv", "text/csv", key="cor_dl_csv",
                               use_container_width=True)
    if result:
        columns[2].download_button("Parameters (CSV)", an.rows_csv([an.cohort_row(annotation, result)]),
                                   f"{stem}_coronal.csv", "text/csv", key="cor_dl_results",
                                   use_container_width=True)
        columns[3].download_button("Report (PDF)", _pdf(annotation, result, auto),
                                   f"{stem}_coronal.pdf", "application/pdf", key="cor_dl_pdf",
                                   use_container_width=True)
        cohort = st.session_state.setdefault(K_COHORT, {})
        row = an.cohort_row(annotation, result)
        known = annotation["recording"] in cohort
        if cohort.get(annotation["recording"]) == row:
            st.caption("This recording is in the front / back cohort below.")
        elif st.button("Update this recording in the cohort" if known
                       else "Add this recording to the front / back cohort", key="cor_cohort_add"):
            cohort[annotation["recording"]] = row
            _rerun()
    st.caption("This page keeps your work until the session ends. Download the JSON file "
               "to resume later or on another computer.")
    if result and SETTINGS.show_reproducibility:
        with st.expander("Reproduce this - Python"):
            st.code(snippet(stem, height), language="python")


def snippet(stem: str, height: float | None) -> str:
    return (
        "import json\n"
        "import myogait as mg\n\n"
        f"data = mg.load_json({stem + '.json'!r})"
        "   # the extracted recording\n"
        f"steps = json.load(open({stem + '_steps.json'!r}, encoding=\"utf-8\"))[\"events\"]\n"
        f"result = mg.analyze_coronal(data, height_m={height}, events=steps)\n"
        "print(result[\"step_width\"], result[\"double_support\"])\n")


def _pdf(annotation: dict, result: dict, auto: dict | None) -> bytes:
    """The report, drawn once per content."""
    key = hashlib.sha256(repr((annotation, an.parameter_rows(result),
                               auto is not None)).encode()).hexdigest()
    held = st.session_state.get("cor_pdf")
    if held is None or held[0] != key:
        import io

        from ..coronal_report import render_coronal_report

        out = io.BytesIO()
        render_coronal_report(out, annotation, result, auto)
        held = st.session_state["cor_pdf"] = (key, out.getvalue())
    return held[1]


# ── Cohort ───────────────────────────────────────────────────────────


def _cohort() -> None:
    """The recordings annotated in this session, side by side."""
    cohort: dict = st.session_state.get(K_COHORT) or {}
    if not cohort:
        return
    st.subheader("Front / back cohort")
    rows = list(cohort.values())
    if any(not r["patient_id"] for r in rows):
        st.caption("Some recordings have no patient ID: each counts as one person. Set it "
                   "in the sidebar, Study / condition, then update the recording.")
    if len({r["mode"] for r in rows}) > 1:
        st.caption("⚠ This cohort mixes corrected and hand-set annotations.")
    lengths = {"cm" if any("(cm)" in k for k in r) else "%" for r in rows}
    if len(lengths) > 1:
        st.warning("Some recordings are in centimetres and others in % of height: enter "
                   "every person's height to compare them.")
    _frame(pd.DataFrame(rows).rename(columns={
        "patient_id": "Patient", "group": "Group", "condition": "Condition", "video": "Video",
        "view": "View", "annotator": "Annotator", "mode": "Mode", "blind": "Blind",
        "events": "Events"}), "cor_cohort_table")
    summary = an.cohort_summary(rows)
    with st.expander("Mean per condition"):
        _frame(pd.DataFrame(summary).rename(columns={
            "condition": "Condition", "parameter": "Parameter", "mean": "Mean", "sd": "SD",
            "patients": "Patients"}), "cor_cohort_summary")
    columns = st.columns(3)
    columns[0].download_button("Cohort (CSV)", an.rows_csv(rows), "front_back_cohort.csv",
                               "text/csv", key="cor_dl_cohort", use_container_width=True)
    columns[1].download_button("Means (CSV)", an.rows_csv(summary), "front_back_means.csv",
                               "text/csv", key="cor_dl_means", use_container_width=True)
    if columns[2].button("Empty the cohort", key="cor_cohort_clear", use_container_width=True):
        st.session_state[K_COHORT] = {}
        _rerun()
