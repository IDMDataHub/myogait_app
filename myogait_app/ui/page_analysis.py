"""Analysis -- the clinical read: one trial, the cohort at a glance,
accuracy against a C3D reference, and the export surface.

A clinician thinks in questions, not in page names. This screen answers the
four that belong on the clinical path; the deeper cohort work -- one
patient over time, one group's statistics, two groups compared -- moved to
**Advanced**, which is now the fullest analysis screen (audit action plan,
chantier B). The scope views themselves are the existing pages, rendered
underneath.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st

from ..pooling import RunResult, analyse_data
from . import (
    page_coronal,
    page_export,
    page_markerbased,
    page_pipeline,
    page_pool,
    state,
)
from .components import page_header

#: Scope labels, in display order.
_RUN = "Trial Explorer"
_MARKERBASED = "Video vs markers"
_ACCURACY = "Accuracy vs C3D"
_CORONAL = "Front / back view"
_EXPORT = "Export"
_SCOPES = (_RUN, _CORONAL, _MARKERBASED, _ACCURACY, _EXPORT)


@dataclass
class _Inventory:
    """What is loaded right now, across the source and cohort stores."""

    source_name: str | None = None
    runs: list = field(default_factory=list)

    @property
    def ok_runs(self) -> list:
        return [r for r in self.runs if r.ok]

    @property
    def n_patients(self) -> int:
        return len({r.patient for r in self.ok_runs})

    @property
    def groupings(self) -> set[str]:
        """Distinct group labels, falling back to conditions when untagged."""
        groups = {r.group for r in self.ok_runs if r.group and r.group not in ("", "unknown")}
        if len(groups) >= 2:
            return groups
        return {r.condition for r in self.ok_runs}

    @property
    def n_reference(self) -> int:
        return sum(1 for r in self.ok_runs if r.is_reference)

    @property
    def has_paired_patient(self) -> bool:
        by_patient: dict[str, set] = {}
        for r in self.ok_runs:
            if r.patient != "?":
                by_patient.setdefault(r.patient, set()).add(r.is_reference)
        return any(kinds == {True, False} for kinds in by_patient.values())


def _inventory() -> _Inventory:
    source = state.get_source()
    return _Inventory(
        source_name=source.name if source is not None else None,
        runs=list(st.session_state.get("pool_runs") or []),
    )


def _default_scope(inv: _Inventory) -> str:
    """The scope matching the data actually loaded (first visit only)."""
    if inv.ok_runs:
        return _ACCURACY
    if page_coronal.is_coronal(state.get_source()):
        return _CORONAL
    return _RUN


def _availability(inv: _Inventory) -> dict[str, str]:
    """Scope -> hint when its data is missing (empty string = ready).

    Video vs markers is driven by ready video+C3D pairs in job
    history, not the loaded cohort -- its own page explains the empty
    case, so no hint is set here (that would need a JobManager call).
    """
    hints: dict[str, str] = {s: "" for s in _SCOPES}
    if not inv.source_name:
        hints[_RUN] = "Load a recording on New assessment first."
    if not inv.has_paired_patient:
        hints[_ACCURACY] = "Needs a C3D reference sharing a patient with a video recording."
    return hints


def _strip(inv: _Inventory) -> None:
    """One line saying what is loaded -- the fix for 'my file is invisible'."""
    parts = []
    parts.append(f"Loaded: **{inv.source_name}**" if inv.source_name else "Loaded: none")
    if inv.runs:
        parts.append(
            f"Cohort: **{len(inv.ok_runs)} run(s)**, {inv.n_patients} patient(s), "
            f"{len(inv.groupings)} group(s), {inv.n_reference} C3D ref(s)"
        )
    else:
        parts.append("Cohort: empty")
    st.caption(" • ".join(parts))

    # Bridge: the loaded single source can join the cohort in one click.
    source = state.get_source()
    if source is not None and source.name not in {r.name for r in inv.runs}:
        if st.button(
            "Add loaded source to cohort", key="bridge_source_to_pool",
            help="Analyses the loaded recording with the auto-detected recipe "
                 "and adds it to the cohort batch, so it counts in the "
                 "Video vs markers and Accuracy views.",
        ):
            with st.spinner("Analysing the loaded recording..."):
                run: RunResult = analyse_data(
                    source.name, source.data, source_key=source.key,
                )
            st.session_state.setdefault("pool_runs", [])
            st.session_state["pool_runs"] = list(st.session_state["pool_runs"]) + [run]
            st.rerun()


def render() -> None:
    # The step annotator needs the height of the window: no folio above it.
    inv = _inventory()
    current = st.session_state.get("analysis_scope") or _default_scope(inv)
    if (current == _CORONAL and inv.source_name
            and "_pending_analysis_scope" not in st.session_state):
        _scopes(inv)
        return
    page_header(
        "Analysis",
        "Pick the question: one trial, a front or back view with its steps "
        "checked by hand, accuracy against a C3D reference, or export -- one patient over time and "
        "group statistics are on Advanced now. Greyed hints say what data "
        "each scope still needs.",
    )

    _strip(inv)
    _scopes(inv)


def _scopes(inv: _Inventory) -> None:
    """The scope selector and the view it selects."""

    # Drop a scope stored by an older app version before the pills widget is
    # created (it raises on out-of-options values). The departed labels
    # ("Single run", "One group", "Two groups", "Patient over time", "Study &
    # conditions") then fall through to the data-aware default below -- for
    # "Single run" that is Trial Explorer, exactly where it used to route.
    pending_scope = st.session_state.pop("_pending_analysis_scope", None)
    pending_scope = {"run": _RUN, "export": _EXPORT, "coronal": _CORONAL}.get(pending_scope)
    if pending_scope:
        st.session_state["analysis_scope"] = pending_scope
    stored = st.session_state.get("analysis_scope")
    if stored is not None and stored not in _SCOPES:
        st.session_state.pop("analysis_scope", None)

    scope = st.pills(
        "Scope", list(_SCOPES), selection_mode="single",
        default=_default_scope(inv), key="analysis_scope",
        label_visibility="collapsed",
    ) or _default_scope(inv)

    hints = _availability(inv)
    if hints.get(scope):
        st.info(hints[scope])

    st.divider()
    # The Analysis folio is enough; the view below must not add its own.
    st.session_state["_embedded_header"] = True
    if scope == _RUN:
        _coronal_pointer()
        page_pipeline.render()
    elif scope == _CORONAL:
        page_coronal.render()
    elif scope == _MARKERBASED:
        page_markerbased.render()
    elif scope == _ACCURACY:
        page_pool.render(show_header=False, mode="accuracy")
    else:
        page_export.render(mode="analysis")


def _coronal_pointer() -> None:
    """Trial Explorer reads side views; say so on a front or back video."""
    if not page_coronal.is_coronal(state.get_source()):
        return
    st.warning("This video looks filmed from the front or the back. The joint angles and "
               "cycles below are made for side views and are not valid here.")
    if st.button("Open Front / back view", type="primary", key="to_coronal"):
        st.session_state["_pending_analysis_scope"] = "coronal"
        st.rerun()
