"""Step annotation without the interface: pictures, events, files, comparison."""
from __future__ import annotations

import json

import numpy as np
import pytest

from myogait_app import annotation as an

FPS, W, H, N = 25.0, 320, 240, 40


def _pivot(first=0, last=N - 1, mirrored=False) -> dict:
    """A standing subject; the anatomical left foot is on the image's right."""
    spots = {"SHOULDER": 0.35, "HIP": 0.55, "ANKLE": 0.80, "FOOT_INDEX": 0.84}
    landmarks = {}
    for side, x in (("LEFT", 0.60), ("RIGHT", 0.45)):
        name = side
        if mirrored:
            x, name = 1 - x, {"LEFT": "RIGHT", "RIGHT": "LEFT"}[side]
        for joint, y in spots.items():
            landmarks[f"{name}_{joint}"] = {"x": x, "y": y}
    return {"meta": {"fps": FPS, "width": W, "height": H, "n_frames": N},
            "extraction": {"was_flipped": mirrored},
            "frames": [{"frame_idx": i, "landmarks": landmarks}
                       for i in range(first, last + 1)]}


@pytest.fixture
def video(tmp_path):
    """Each picture's grey level tells its frame number."""
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "walk.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    if not out.isOpened():
        pytest.skip("no MJPG encoder")
    for i in range(N):
        out.write(np.full((H, W, 3), 20 + 5 * i, np.uint8))
    out.release()
    return path


def _events(**frames) -> dict:
    return an.clean_events({k: [{"frame": f, "source": "manual"} for f in v]
                            for k, v in frames.items()}, FPS)


def test_every_picture_is_its_own_frame(video):
    import cv2

    strip = an.build_strip(_pivot(first=7, last=30), video)
    assert (strip.first, strip.count) == (7, 24)
    assert len(strip.offsets) == 49 and strip.offsets[-1] == len(strip.blob)
    for k in range(strip.count):
        for j, size in ((0, strip.body_size), (1, strip.feet_size)):
            jpeg = strip.blob[strip.offsets[2 * k + j]:strip.offsets[2 * k + j + 1]]
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            assert image.shape == (size[1], size[0])
            level = image[size[1] // 2, size[0] // 2]
            assert abs(int(level) - (20 + 5 * (k + 7))) <= 2


def test_mirrored_landmarks_give_the_same_pictures_and_sides(video):
    plain, mirrored = (an.build_strip(_pivot(mirrored=m), video) for m in (False, True))
    np.testing.assert_allclose(plain.feet, mirrored.feet, atol=1e-3)
    assert plain.blob == mirrored.blob
    left_x, _, right_x, _ = plain.feet[0]
    assert left_x > right_x


def test_another_video_is_refused(video):
    wrong_size, wrong_length = _pivot(), _pivot()
    wrong_size["meta"]["width"] = 640
    wrong_length["meta"]["n_frames"] = N + 10
    with pytest.raises(an.VideoMismatch, match="320x240"):
        an.build_strip(wrong_size, video)
    with pytest.raises(an.VideoMismatch, match="40 frames"):
        an.build_strip(wrong_length, video)
    with pytest.raises(an.VideoMismatch, match="opened"):
        an.build_strip(_pivot(), video.with_name("absent.avi"))


def test_unmoved_automatic_event_keeps_its_exact_time():
    out = an.clean_events({
        "left_hs": [{"frame": 10, "time": 0.412}, {"time": 1.0}],
        "left_to": [{"frame": 20, "time": 0.812, "source": "manual"}],
        "right_hs": [{"frame": 30, "time": 0.4}]}, FPS)
    assert [e["time"] for e in out["left_hs"]] == [0.412, 1.0]
    assert out["left_hs"][1]["frame"] == 25
    assert out["left_to"][0]["time"] == 0.8      # set by hand: at its frame
    assert out["right_hs"][0]["time"] == 1.2     # time that does not belong to it


def test_files_round_trip():
    events = _events(left_hs=[3, 30], left_to=[19], right_hs=[16], right_to=[5])
    events["left_hs"][0].update(source="auto", time=0.126, checked=False)
    made = an.make_annotation(events, video="marché.mp4", fps=FPS, n_frames=N,
                              rater="AB", mode="blank")
    back = an.loads(an.dumps(made), fps=FPS, first=0, last=N - 1)
    assert back == made
    rows = an.events_csv(made).decode("utf-8").splitlines()
    assert rows[1] == "marché.mp4,AB,left,heel_strike,3,0.1260,auto,0"
    assert rows[2].endswith("right,toe_off,5,0.2000,manual,1")   # by hand: checked
    assert len(rows) == 6


@pytest.mark.parametrize("raw, message", [
    (b"not json", "not a step annotation"),
    (b"[]", "not a step annotation"),
    (b'{"fps": 25}', "not a step annotation"),
    (json.dumps({"schema": 9, "fps": 25, "events": {}}).encode(), "format 9"),
    (json.dumps({"schema": 1, "fps": 60, "events": {}}).encode(), "60 frames"),
    (json.dumps({"schema": 1, "fps": 25, "events": {"left_hs": [{"frame": 99}]}}).encode(),
     "another video"),
])
def test_foreign_files_are_refused(raw, message):
    with pytest.raises(ValueError, match=message):
        an.loads(raw, fps=FPS, first=0, last=N - 1)


def test_comparison_counts_and_times():
    auto = _events(left_hs=[10, 40, 70], left_to=[25])
    manual = _events(left_hs=[11, 43], left_to=[25, 55])
    rows = {r["event"]: r for r in an.compare_events(auto, manual)}
    strike, off = rows["Left heel strike"], rows["Left toe off"]
    assert (strike["matched"], strike["added"], strike["removed"]) == (2, 0, 1)
    assert (strike["median_ms"], strike["max_abs_ms"]) == (80, 120)
    assert (off["matched"], off["added"], off["median_ms"]) == (1, 1, 0)
    assert rows["Right toe off"]["median_ms"] is None


def test_order_warnings():
    good = _events(left_hs=[0, 30], left_to=[18, 48], right_hs=[15], right_to=[33])
    assert an.order_warnings(good) == []
    assert "without a toe off" in an.order_warnings(_events(left_hs=[0, 30]))[0]
    assert "ms apart" in an.order_warnings(_events(right_hs=[10], right_to=[11]))[0]
    assert an.order_warnings(_events(left_hs=[0, 100])) == []      # a turn
