"""Analysis scope selection after the Advanced relocation.

Analysis is now five scopes: Trial Explorer, Front / back view, Video vs markers,
Accuracy vs C3D, Export. "One group" / "Two groups" / "Patient over time"
moved to Advanced tabs. The page must open on the view that matches the
data actually loaded, survive scope labels stored by an older app version
(including the three that left), and expose the export surface as a scope
of its own.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from myogait_app.pooling import RunResult

APP_PY = Path(__file__).resolve().parents[1] / "app.py"

SCOPES = ("Trial Explorer", "Front / back view", "Video vs markers", "Accuracy vs C3D", "Export")
DEPARTED = ("One group", "Two groups", "Patient over time", "Study & conditions")


def _pool_fixture(conditions=("base",)) -> list[RunResult]:
    curve = [float(i) for i in range(101)]
    cycles = {"cycles": [{"side": "left", "cycle_id": 1,
                          "angles_normalized": {"hip": curve, "knee": curve, "ankle": curve}}],
              "summary": {}}
    return [
        RunResult(f"{cond}_{i}.json", {"patient_id": f"P{i}", "condition": cond},
                  ok=True, kind="video", cycles=cycles, stats={})
        for i, cond in enumerate(conditions)
    ]


def _app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP_PY), default_timeout=60)
    app.run()
    app.session_state["nav_page"] = "Analysis"
    return app


def test_loaded_cohort_defaults_to_accuracy_scope() -> None:
    # A loaded cohort is the input for Accuracy vs C3D; Markerbased vs
    # Monocular is history-driven, not cohort-driven, so the cohort opens
    # on Accuracy.
    app = _app()
    app.session_state["pool_runs"] = _pool_fixture()
    app.run()
    assert app.session_state["analysis_scope"] == "Accuracy vs C3D"


def test_multi_condition_cohort_also_defaults_to_accuracy() -> None:
    app = _app()
    app.session_state["pool_runs"] = _pool_fixture(("pre", "post"))
    app.run()
    assert app.session_state["analysis_scope"] == "Accuracy vs C3D"


def test_no_data_defaults_to_trial_explorer() -> None:
    app = _app()
    app.run()
    assert app.session_state["analysis_scope"] == "Trial Explorer"


@pytest.mark.parametrize("stale", DEPARTED)
def test_a_departed_scope_value_is_dropped_not_fatal(stale) -> None:
    app = _app()
    app.session_state["analysis_scope"] = stale
    app.run()
    assert not app.exception
    assert app.session_state["analysis_scope"] in SCOPES


def test_stale_scope_value_is_dropped_not_fatal() -> None:
    app = _app()
    app.session_state["analysis_scope"] = "Some renamed scope"
    app.run()
    assert not app.exception
    assert app.session_state["analysis_scope"] in SCOPES


def test_legacy_single_run_label_lands_on_trial_explorer() -> None:
    # "Single run" was the pre-refonte label for Trial Explorer. The
    # _LEGACY_SCOPES remap that used to translate it is gone (audit C4); an
    # unknown stored value is now simply dropped, and with no data loaded
    # the data-aware default is Trial Explorer -- the same destination.
    app = _app()
    app.session_state["analysis_scope"] = "Single run"
    app.run()
    assert not app.exception
    assert app.session_state["analysis_scope"] == "Trial Explorer"


def test_export_scope_renders_without_error() -> None:
    app = _app()
    app.session_state["analysis_scope"] = "Export"
    app.run()
    assert not app.exception
    assert app.session_state["analysis_scope"] == "Export"
