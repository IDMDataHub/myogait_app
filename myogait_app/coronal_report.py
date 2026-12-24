"""One-page PDF of a front / back view analysis.

Same page, colours and header as ``mocap_report.py``; Streamlit-free. It says
how the steps were annotated, because that decides how far to trust the numbers.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .annotation import count_events, parameter_rows
from .branding import BRANDING
from .charts.coronal import double_supports
from .mocap_report import _fig, _logo_header, plt

METHOD = {
    ("corrected", False): "Steps detected automatically, then corrected by hand{by}",
    ("blank", False): "Steps set by hand{by}",
    ("blank", True): "Steps set by hand{by}, without seeing the automatic detection",
}


def show(value) -> str:
    return "–" if value is None else f"{value:.4g}"


def render_coronal_report(path: str | Path | BinaryIO, annotation: dict, result: dict,
                          auto: dict | None = None) -> None:
    """Write the report. *auto* adds a column with the automatic result."""
    study = annotation["study"]
    who = " · ".join(filter(None, (
        study.get("patient_id"), study.get("condition"),
        "front and back views" if result["view"] == "both" else f"{result['view']} view")))
    ink, muted = BRANDING.ink_light, BRANDING.ink_muted_light
    with PdfPages(path) as pdf:
        fig = _fig()
        _logo_header(fig, "Front / back view", who)
        ann = f" by {annotation['rater']}" if annotation["rater"] else ""
        fig.text(0.06, 0.835, METHOD[annotation["mode"], annotation["blind"]].format(by=ann) + ": "
                 f"{count_events(annotation['events'])} events. Video: {annotation['video']}",
                 fontsize=9, color=muted)

        # --- table
        rows = parameter_rows(result)
        before = [r["value"] for r in parameter_rows(auto)] if auto else None
        y, group = 0.785, None
        fig.text(0.40, y, "Annotated", fontsize=8.5, color=muted, ha="right")
        if auto:
            fig.text(0.48, y, "Automatic", fontsize=8.5, color=muted, ha="right")
        for i, row in enumerate(rows):
            if row["group"] != group:
                group = row["group"]
                y -= 0.036
                fig.text(0.06, y, group, fontsize=10.5, fontweight="bold", color=ink)
            y -= 0.028
            unit = f" ({row['unit']})" if row["unit"] else ""
            fig.text(0.07, y, row["parameter"] + unit, fontsize=9.5, color=ink)
            fig.text(0.40, y, show(row["value"]), fontsize=9.5, color=ink, ha="right")
            if auto:
                fig.text(0.48, y, show(before[i]), fontsize=9.5, color=muted, ha="right")

        # --- figures
        def axes(box, title):
            ax = fig.add_axes(box)
            ax.set_facecolor(BRANDING.surface_light)
            ax.set_title(title, fontsize=10, loc="left", color=ink)
            ax.tick_params(labelsize=8, colors=muted)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            return ax

        steps = sorted(result["series"]["steps"], key=lambda s: s["time_s"])
        length = "cm" if result["calibrated"] else "% of height"
        ax = axes((0.56, 0.59, 0.38, 0.21), f"Width of each step ({length})")
        ax.bar(range(1, len(steps) + 1), [s["width"] for s in steps], width=0.6,
               color=[BRANDING.color_for_side(s["side"]) for s in steps])
        ax.set_xticks(range(1, len(steps) + 1))
        ax.set_xlabel("step · blue: left, black: right", fontsize=8, color=muted)
        time = np.array(result["series"]["time_s"])
        # leave a gap between two passes instead of joining them
        gaps = [int(np.searchsorted(time, p["start_s"])) for p in result["passes"][1:]]
        spans = double_supports(result["events"], result["passes"])
        for box, key, title in (((0.56, 0.35, 0.38, 0.15), "trunk_lean_deg", "Trunk lean (°)"),
                                ((0.56, 0.13, 0.38, 0.15), "pelvic_obliquity_deg",
                                 "Pelvic obliquity (°), exploratory")):
            ax = axes(box, title)
            values = np.insert(np.array(result["series"][key], float), gaps, np.nan)
            ax.plot(np.insert(time, gaps, time[gaps]) if gaps else time, values,
                    color=BRANDING.accent_mark, linewidth=1.4)
            for start, end in spans:
                ax.axvspan(start, end, color=BRANDING.accent, alpha=0.35, linewidth=0)
        ax.set_xlabel("time (s) · shaded: double support", fontsize=8, color=muted)

        notes = list(result["warnings"])
        if auto and annotation["mode"] == "corrected":
            notes.append("Annotated values started from the automatic ones: their agreement "
                         "does not measure accuracy.")
        notes.append("Pelvic obliquity is exploratory. Research use, not a diagnosis.")
        fig.text(0.06, 0.055, "\n".join(notes), fontsize=7.5, color=muted, va="bottom", wrap=True)
        from myogait import __version__

        fig.text(0.94, 0.03, f"app myogait, myogait {__version__}", fontsize=8, color=muted, ha="right")
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)
