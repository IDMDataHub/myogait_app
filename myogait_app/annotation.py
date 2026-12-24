"""Manual step annotation for front and back views, without any Streamlit.

myogait owns the detection (``detect_coronal_events``) and every parameter
(``analyze_coronal``); this module only prepares the pictures to look at,
moves events in and out of files, and compares two sets of events.

Sides are always **anatomical** and pictures always show the original video:
``extract`` may have mirrored the landmarks (``extraction.was_flipped``), which
is undone here just as ``analyze_coronal`` undoes it.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = 1
EVENT_KEYS = ("left_hs", "left_to", "right_hs", "right_to")
EVENT_LABELS = {
    "left_hs": "Left heel strike", "left_to": "Left toe off",
    "right_hs": "Right heel strike", "right_to": "Right toe off",
}
#: Two events of one type closer than this are the same one. Successive events
#: of one type are a full stride apart, so this cannot bridge two steps.
MATCH_S = 0.25
MAX_FRAMES = 5400
_BUDGET_BYTES = 60_000_000


class VideoMismatch(ValueError):
    """The video is not the one these landmarks were extracted from."""


# ------------------------------------------------------------------ pictures
@dataclass
class FrameStrip:
    """Two JPEG crops per frame: the whole subject and a close-up of the feet."""

    first: int
    count: int
    blob: bytes
    #: ``2 * count + 1`` byte offsets: body 0, feet 0, body 1, feet 1, ...
    offsets: list[int]
    body_size: tuple[int, int]
    feet_size: tuple[int, int]
    #: Per frame ``[left_x, left_y, right_x, right_y]`` of the anatomical feet
    #: in the close-up, 0-1, or None where they are not tracked.
    feet: list = field(default_factory=list)


def _tracks(data: dict, names: tuple[str, ...]) -> tuple[int, int, dict]:
    """First and last frame index, and landmarks in original-image pixels."""
    frames = data.get("frames") or []
    if not frames:
        raise ValueError("This recording holds no tracked frame.")
    meta = data.get("meta") or {}
    w, h = float(meta["width"]), float(meta["height"])
    mirrored = (data.get("extraction") or {}).get("was_flipped") is True
    idx = [int(f.get("frame_idx", i)) for i, f in enumerate(frames)]
    first, last = min(idx), max(idx)
    out = {}
    for name in names:
        source = name
        if mirrored:
            side, rest = name.split("_", 1)
            source = ("RIGHT_" if side == "LEFT" else "LEFT_") + rest
        xy = np.full((last - first + 1, 2), np.nan)
        for i, frame in zip(idx, frames):
            lm = (frame.get("landmarks") or {}).get(source) or {}
            if lm.get("x") is not None and lm.get("y") is not None:
                x = float(lm["x"])
                xy[i - first] = ((1 - x if mirrored else x) * w, float(lm["y"]) * h)
        out[name] = xy
    return first, last, out


def _smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Gap-filled moving average, so the crop follows without shaking."""
    ok = np.isfinite(x)
    if not ok.any():
        raise ValueError("The subject's hips and feet are not tracked.")
    n = np.arange(len(x))
    x = np.interp(n, n[ok], x[ok])
    window = max(1, min(window, len(x))) | 1
    padded = np.pad(x, window // 2, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def _crop(image: np.ndarray, cx: float, cy: float, w: float, h: float,
          size: tuple[int, int]) -> np.ndarray:
    import cv2

    matrix = np.array([[size[0] / w, 0, size[0] / 2 - cx * size[0] / w],
                       [0, size[1] / h, size[1] / 2 - cy * size[1] / h]])
    shrinks = size[0] < w
    return cv2.warpAffine(image, matrix, size,
                          flags=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR)


def build_strip(data: dict, video: str | Path) -> FrameStrip:
    """Decode *video* and crop it around the subject, frame by frame.

    Frames are read one after the other, exactly as ``myogait.extract`` does,
    so picture ``i`` is the picture landmark frame ``i`` came from. Seeking, or
    a browser video player, does not guarantee that.
    """
    import cv2

    first, last, p = _tracks(data, (
        "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP", "LEFT_ANKLE",
        "RIGHT_ANKLE", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"))
    count = last - first + 1
    if count > MAX_FRAMES:
        raise ValueError(f"{count} frames is too long to annotate at once "
                         f"(limit {MAX_FRAMES}). Trim the video first.")
    meta = data.get("meta") or {}
    window = int(float(meta.get("fps") or 30))
    hips = (p["LEFT_HIP"] + p["RIGHT_HIP"]) / 2
    ankles = (p["LEFT_ANKLE"] + p["RIGHT_ANKLE"]) / 2
    shoulders = (p["LEFT_SHOULDER"] + p["RIGHT_SHOULDER"]) / 2
    size = np.maximum(_smooth(ankles[:, 1] - shoulders[:, 1], window), 20.0)
    hip_x, ankle_y = _smooth(hips[:, 0], window), _smooth(ankles[:, 1], window)

    # the longer the recording, the smaller the pictures
    scale, quality = (1.0, 82) if count <= 1500 else (0.75, 75)
    body_size = (int(300 * scale), int(480 * scale))
    feet_size = (int(640 * scale), int(480 * scale))
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise VideoMismatch("This video cannot be opened.")
    chunks, offsets, feet, total, index = [], [0], [], 0, 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if index == 0 and image.shape[:2] != (int(meta["height"]), int(meta["width"])):
                raise VideoMismatch(
                    f"This video is {image.shape[1]}x{image.shape[0]}, the recording "
                    f"was extracted from {meta['width']}x{meta['height']}.")
            k = index - first
            index += 1
            if not 0 <= k < count:
                continue
            body_h = 1.65 * size[k]
            feet_h = 0.42 * size[k]
            boxes = ((hip_x[k], ankle_y[k] - 0.62 * size[k],
                      body_h * body_size[0] / body_size[1], body_h, body_size),
                     (hip_x[k], ankle_y[k],
                      feet_h * feet_size[0] / feet_size[1], feet_h, feet_size))
            for box in boxes:
                encoded = cv2.imencode(".jpg", _crop(image, *box),
                                       [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
                chunks.append(encoded)
                total += len(encoded)
                offsets.append(total)
            if total > 2 * _BUDGET_BYTES:
                raise ValueError("This recording is too heavy to annotate at once. "
                                 "Trim the video first.")
            cx, cy, w, h, _ = boxes[1]
            spots = []
            for side in ("LEFT", "RIGHT"):
                spot = (p[f"{side}_ANKLE"][k] + p[f"{side}_FOOT_INDEX"][k]) / 2
                spots += [(spot[0] - cx) / w + 0.5, (spot[1] - cy) / h + 0.5]
            feet.append([round(float(v), 4) for v in spots]
                        if np.all(np.isfinite(spots)) else None)
    finally:
        capture.release()
    expected = int(meta.get("n_frames") or last + 1)
    if index != expected or len(feet) != count:
        raise VideoMismatch(f"This video holds {index} frames, the recording was "
                            f"extracted from {expected}.")
    return FrameStrip(first, count, b"".join(chunks), offsets, body_size, feet_size, feet)


# -------------------------------------------------------------------- events
def clean_events(events: dict | None, fps: float) -> dict:
    """The four event lists, sorted, one per frame, with frame and time.

    Detection places events between two frames. An automatic event that was not
    moved keeps that finer time, so confirming it changes no result; an event
    set by hand is at its frame.
    """
    out = {}
    for key in EVENT_KEYS:
        rows = {}
        for event in (events or {}).get(key) or []:
            frame = event.get("frame")
            if frame is None:
                frame = round(float(event["time"]) * fps)
            frame = int(frame)
            source = "manual" if event.get("source") == "manual" else "auto"
            time = event.get("time")
            if source == "manual" or time is None or abs(float(time) * fps - frame) > 1:
                time = frame / fps
            rows[frame] = {"frame": frame, "time": round(float(time), 6), "source": source,
                           "checked": source == "manual" or bool(event.get("checked"))}
        out[key] = [rows[f] for f in sorted(rows)]
    return out


def count_events(events: dict) -> int:
    return sum(len(events.get(k) or []) for k in EVENT_KEYS)


def order_warnings(events: dict) -> list[str]:
    """Places where one foot does not alternate heel strike and toe off."""
    found = []
    for side in ("left", "right"):
        rows = sorted([(e["time"], kind) for kind in ("hs", "to")
                       for e in events.get(f"{side}_{kind}") or []])
        names = {"hs": "heel strikes", "to": "toe offs"}
        for (t0, a), (t1, b) in zip(rows, rows[1:]):
            # a longer silence is a turn or a stop, not a forgotten event
            if a == b and t1 - t0 < 2.5:
                missing = "toe off" if a == "hs" else "heel strike"
                found.append(f"{side.capitalize()} foot: two {names[a]} in a row at "
                             f"{t0:.2f} s and {t1:.2f} s, without a {missing} between them.")
            elif a != b and t1 - t0 < 0.1:
                found.append(f"{side.capitalize()} foot: heel strike and toe off only "
                             f"{1000 * (t1 - t0):.0f} ms apart at {t0:.2f} s.")
    return found


def compare_events(auto: dict, manual: dict) -> list[dict]:
    """Per event type: matched, added and removed events, timing difference.

    Differences are annotated minus automatic, in milliseconds.
    """
    rows = []
    for key in EVENT_KEYS:
        a = [e["time"] for e in auto.get(key) or []]
        m = [e["time"] for e in manual.get(key) or []]
        pairs = sorted((abs(y - x), i, j) for i, x in enumerate(a)
                       for j, y in enumerate(m) if abs(y - x) <= MATCH_S)
        used_a, used_m, diffs = set(), set(), []
        for _, i, j in pairs:
            if i not in used_a and j not in used_m:
                used_a.add(i)
                used_m.add(j)
                diffs.append(1000 * (m[j] - a[i]))
        rows.append({
            "event": EVENT_LABELS[key], "matched": len(diffs),
            "added": len(m) - len(diffs), "removed": len(a) - len(diffs),
            "median_ms": round(float(np.median(diffs))) if diffs else None,
            "max_abs_ms": round(max(map(abs, diffs))) if diffs else None,
        })
    return rows


# --------------------------------------------------------------------- files
def make_annotation(events: dict, *, video: str, fps: float, n_frames: int,
                    rater: str = "", mode: str = "corrected") -> dict:
    return {"schema": SCHEMA, "video": video, "fps": fps, "n_frames": n_frames,
            "rater": rater, "mode": mode, "events": clean_events(events, fps)}


def dumps(annotation: dict) -> bytes:
    return json.dumps(annotation, indent=1, ensure_ascii=False).encode("utf-8")


def loads(raw: bytes, *, fps: float, first: int, last: int) -> dict:
    """Read an annotation file, refusing one that belongs to another video."""
    try:
        annotation = json.loads(raw)
        schema, events = annotation["schema"], annotation["events"]
        their_fps = float(annotation["fps"])
        if schema != SCHEMA:
            raise ValueError(f"This file uses annotation format {schema}, "
                             f"this app reads format {SCHEMA}.")
        cleaned = clean_events(events, their_fps)
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError,
            UnicodeDecodeError) as exc:
        raise ValueError("This is not a step annotation file.") from exc
    if abs(their_fps - fps) > 0.01:
        raise ValueError(f"These annotations were made at {their_fps:g} frames per "
                         f"second, this recording runs at {fps:g}.")
    outside = [e["frame"] for k in EVENT_KEYS for e in cleaned[k]
               if not first <= e["frame"] <= last]
    if outside:
        raise ValueError(f"{len(outside)} event(s) fall outside this recording: "
                         "the file belongs to another video.")
    return {**annotation, "events": cleaned}


def events_csv(annotation: dict) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["video", "rater", "side", "event", "frame", "time_s", "source", "checked"])
    rows = [(e["frame"], key, e) for key in EVENT_KEYS for e in annotation["events"][key]]
    for frame, key, e in sorted(rows, key=lambda r: (r[0], r[1])):
        side, kind = key.split("_")
        writer.writerow([annotation["video"], annotation["rater"], side,
                         "heel_strike" if kind == "hs" else "toe_off", frame,
                         f"{e['time']:.4f}", e["source"], int(e["checked"])])
    return out.getvalue().encode("utf-8")


# ---------------------------------------------------------------- parameters
def parameter_rows(result: dict | None) -> list[dict]:
    """``analyze_coronal``'s output as flat rows: group, parameter, unit, value."""
    if not result:
        return []
    unit, label = ("cm", "cm") if result.get("calibrated") else ("pct_height", "% of height")
    width, support = result["step_width"], result["double_support"]
    trunk, pelvis = result["trunk_sway"], result["pelvic_obliquity"]

    def ms(value):
        return None if value is None else round(1000 * value)

    pelvis_group = "Pelvic obliquity (exploratory)"
    return [{"group": g, "parameter": p, "unit": u, "value": v} for g, p, u, v in (
        ("Step width", "Mean", label, width.get(f"mean_{unit}")),
        ("Step width", "Variability (SD)", label, width.get(f"sd_{unit}")),
        ("Step width", "Left", label, width.get(f"left_{unit}")),
        ("Step width", "Right", label, width.get(f"right_{unit}")),
        ("Step width", "Asymmetry", "%", width.get("asymmetry_pct")),
        ("Step width", "Steps used", "", width.get("n")),
        ("Double support", "Share of the stride", "%", support.get("pct_of_stride")),
        ("Double support", "Mean duration", "ms", ms(support.get("mean_s"))),
        ("Double support", "Left foot leading", "ms", ms(support.get("left_leading_s"))),
        ("Double support", "Right foot leading", "ms", ms(support.get("right_leading_s"))),
        ("Double support", "Stride time", "ms", ms(support.get("stride_time_s"))),
        ("Trunk sway", "Lateral lean, range", "°", trunk.get("lean_rom_deg")),
        ("Trunk sway", "Shoulder excursion", label, trunk.get(f"shoulder_excursion_{unit}")),
        (pelvis_group, "Range", "°", pelvis.get("rom_deg")),
        (pelvis_group, "Drop during left stance", "°",
         pelvis.get("contralateral_drop_left_stance_deg")),
        (pelvis_group, "Drop during right stance", "°",
         pelvis.get("contralateral_drop_right_stance_deg")),
    )]
