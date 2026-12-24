<p align="center">
  <img src="docs/readme/banner.svg" alt="myogait app — markerless gait analysis workbench" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/myogait-app/"><img src="https://img.shields.io/pypi/v/myogait-app?style=flat-square&color=111213&label=PyPI" alt="PyPI"></a>
  <a href="https://pypi.org/project/myogait/"><img src="https://img.shields.io/pypi/v/myogait?style=flat-square&color=c21b16&label=myogait" alt="myogait"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1b4fb0?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.12-f0b90b?style=flat-square&labelColor=111213" alt="Python 3.10-3.12">
</p>

**A video of someone walking in, joint-angle curves, gait cycles and
spatio-temporal parameters out — in a browser, without writing code.**
myogait app is the interactive workbench of the
[myogait](https://github.com/IDMDataHub/myogait) markerless gait-analysis
toolkit: every parameter is a control, the figures redraw on the same recording,
and each screen hands back the exact Python, YAML and CLI that produced it.

> **Research and screening tool, not a diagnostic device.** Pathology screens,
> clinical scores and normative comparisons are heuristic and labelled as such
> where they appear; read them alongside the kinematic curves.

<table>
<tr>
<td width="25%" valign="top"><img src="docs/readme/square.svg" width="18" height="18" alt=""><br><b>Import</b><br>A video (pose extracted on the GPU), a Vicon <code>.c3d</code> trial or a myogait JSON, attached to a patient.</td>
<td width="25%" valign="top"><img src="docs/readme/circle.svg" width="18" height="18" alt=""><br><b>Analyse</b><br>Hip, knee and ankle curves, gait cycles, cadence, stance, symmetry — updated live.</td>
<td width="25%" valign="top"><img src="docs/readme/triangle.svg" width="18" height="18" alt=""><br><b>Compare</b><br>Video against markers, a patient over time, two groups, two settings.</td>
<td width="25%" valign="top"><img src="docs/readme/bar.svg" width="18" height="18" alt=""><br><b>Export</b><br>Data files, figures, a PDF report and a provenance record of every setting.</td>
</tr>
</table>

<p align="center">
  <img src="docs/readme/screen_import.jpg" width="49%" alt="New assessment: the validated Sapiens 2 model is the default">
  <img src="docs/readme/screen_cycles.jpg" width="49%" alt="Trial Explorer: knee flexion over the gait cycle, left and right">
  <img src="docs/readme/screen_spatiotemporal.jpg" width="49%" alt="Spatio-temporal parameters">
  <img src="docs/readme/screen_export.jpg" width="49%" alt="Export: data files, OpenSim, C3D, PDF report">
</p>
<p align="center"><sub>The bundled example walk (healthy adult, hand-held GoPro, Sapiens landmarks; CC BY 4.0) — <b>New assessment › Load the example</b>.</sub></p>

## <img src="docs/readme/square.svg" width="18" height="18" alt=""> Quick start

```bash
pip install "myogait-app"            # the app and myogait
pip install "myogait[sapiens2]"      # the validated pose model (Sapiens 2)
myogait setup-sapiens2               # once: download the model weights
myogait-app                          # opens http://localhost:8501
```

The defaults are the validated myogait recipe — Sapiens 2 pose model, 8 Hz
landmark filter, unscaled angles, Zeni gait events, there-and-back direction
filter and rejection of atypical cycles — so a first analysis needs no tuning.
An NVIDIA (CUDA) or Intel Arc (XPU) GPU makes video extraction several times
faster; see [GPU acceleration](#gpu-acceleration).

<details>
<summary><b>Install from source, other pose models, Windows notes</b></summary>

```bash
# Windows PowerShell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install .
pip install ".[mediapipe]"  # or ".[yolo]": lighter, less accurate backends
python scripts/setup_gpu.py   # optional: NVIDIA/Intel GPU acceleration
myogait-app
```

On Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
myogait-app --server.address 127.0.0.1
```

`.[backends]` is a comprehensive GPU-workstation profile; it can install large
frameworks such as Torch. `pip install ".[dev]"` adds the test, build and
dependency-audit tools.

</details>

## <img src="docs/readme/circle.svg" width="18" height="18" alt=""> Validation

The kinematics, events and spatio-temporal parameters come from myogait, which
is validated against marker-based motion capture: see
[myogait's validation](https://github.com/IDMDataHub/myogait/tree/master/validation).
The app adds no gait algorithm of its own; the automatic recipe choice
(overground vs standing-start clip, there-and-back walkway) is myogait's
`detect_recipe`, the same one `run_auto` uses.

## <img src="docs/readme/triangle.svg" width="18" height="18" alt=""> Installation in depth

### Reproducible study environment

`constraints-study-linux-py312.txt` records the exact dependency graph verified
for Linux and CPython 3.12. Use it to create a stable study environment:

```bash
python3 -m venv .venv-study
source .venv-study/bin/activate
pip install -c constraints-study-linux-py312.txt .
```

It is intentionally platform-specific. Regenerate an equivalent lock file in a
fresh virtual environment when using Windows/macOS or when deliberately updating
the app or `myogait`.

### Windows: long paths for GPU/XPU environments

Intel XPU wheels can exceed Windows' legacy `MAX_PATH` limit when the virtual
environment lives deep in a project directory. The simplest solution needs no
administrator access: create a short virtual environment such as `C:\mg\venv`.

```powershell
py -3.12 -m venv C:\mg\venv
C:\mg\venv\Scripts\Activate.ps1
python scripts/setup_gpu.py --venv C:\mg\venv
pip install -r requirements.txt
```

Alternatively, an administrator may enable `LongPathsEnabled` once for the
machine and restart their session. Do not use the `\\?\` path prefix with pip:
it conflicts with relative paths created internally by package installers. For
Git on Windows, also run `git config --global core.longpaths true`.

Then open **New assessment** and load a pivot JSON or a video — or follow
[**TUTORIAL.md**](TUTORIAL.md) for a five-minute walkthrough from an
uploaded video to the first kinematic curves and everything else the app
can measure.

## <img src="docs/readme/bar.svg" width="18" height="18" alt=""> Environment requirements

The app probes the environment at startup and disables what the installed
version cannot do, rather than failing at click time. Two versions matter:

| Package | Minimum | Why |
|---|---|---|
| `myogait` | **0.6.1** | Below it, `apply_linear_detrend` does not exist, and Sapiens 2, the clinical scores and the VICON block are missing or behave differently. |
| `gaitkit` | **1.4.8** | The `gk_*` event detectors the comparator puts in competition come from here. 1.3.x does not provide them. |

That floor is a *minimum*, not a recommendation: **0.8.0 fixed a critical
`load_c3d` bug** (each axis was normalised by its own range instead of
isotropically, distorting every angle computed from a non-square recording)
and a hip-sign inversion, benchmarked against marker-based optical motion
capture. **0.8.2** carries the same isotropy fix into the spatial metrics:
`step_length`/`walking_speed` now de-normalise distances to source pixels
before scaling, so step and stride length are no longer under-estimated by
the frame aspect ratio (~1.78× on 16:9) on landscape video. The
segment-calibration cross-check follows myogait here
(`runtime.step_length_isotropic_native`), applying the same de-normalisation
only on 0.8.2+ so the two panels stay comparable on any install. Everything
below this app degrades gracefully on an older install, but a C3D-heavy or
step-length workflow specifically wants 0.8.2 or newer.

Below **0.8.0**, `load_c3d` normalises the antero-posterior and vertical axes
independently, distorting angles on any non-square recording; the C3D tab's
"Correct the aspect ratio" control (`myogait_app/c3d_utils.py`) compensates
for it. From 0.8.0 on the fix is native (isotropic normalisation) and the app
detects this (`runtime.c3d_isotropic_native`) to stop offering that control,
so it never double-corrects. From **0.7.0**, `load_c3d`/`detect_c3d_convention`
can autodetect the marker-naming convention a C3D file uses across five
registered conventions (Plug-in Gait, ISB, Helen Hayes, BioCV, and this app's
own addition for the Nature Scientific Data "Multimodal Gait Dataset") — the
C3D tab tries this first and shows which one it picked, falling back to its
own alias-and-keyword scan only when that cannot resolve enough landmarks.

```bash
pip install --upgrade \
  "myogait[mediapipe,yolo,vitpose,rtmw,sapiens,sapiens2,alphapose,detectron2,excel,yaml,loess,wavelet] @ git+https://github.com/IDMDataHub/myogait.git@master" \
  "gaitkit>=1.4.8" ezc3d "c3d>=0.5"
```

Do **not** request the `myogait[c3d]` extra directly: its `pyproject.toml` pins
`ezc3d>=2.0`, which PyPI has never published for any platform (1.7.2 is the
newest available), so requesting it fails the whole install. C3D import only
needs `ezc3d` (any resolvable version); C3D export needs the separate `c3d`
package — both are installed unbundled above instead.

Every pose backend myogait implements is requested above except two: `mmpose`
(OpenMMLab's usual install path resolves `mmcv` through its own `mim install`,
not plain pip — myogait's own `[all]`/`[full]` extras exclude it for the same
reason) and `intel-extension-for-pytorch` (see GPU acceleration, next). The
model picker on **New assessment** always lists every backend regardless — an
uninstalled one shows the exact command to add it, instead of disappearing.
`detectron2`'s extra installs only its prerequisite (`torch`): the
`detectron2` package itself is not on PyPI under any name, on any platform,
and needs a from-source build (`pip install
git+https://github.com/facebookresearch/detectron2.git`, a C++ toolchain, and
some tolerance for an unmaintained project pinned to older PyTorch/Python).

### GPU acceleration

PyPI's default `torch` wheel is CPU-only on Windows. Run this once, after
`pip install -r requirements.txt` and before `streamlit run app.py`, and
there is nothing else to configure:

```bash
python scripts/setup_gpu.py
```

It detects the machine (an NVIDIA GPU via `nvidia-smi`'s reported driver
CUDA version, an Intel CPU on Windows for Arc/Xe) and installs the matching
`torch` build from PyTorch's own dedicated wheel index — the same install a
person would otherwise have to look up on
[pytorch.org](https://pytorch.org/get-started/locally/) and run by hand. A
no-op, safely, on a machine with no GPU it recognises or one where torch
already has working acceleration.

This is *not* the same automatic path myogait itself offers
(`myogait.models.base.ensure_xpu_torch`, `MYOGAIT_AUTO_XPU=1`): that one ends
in `os.execv`, which *replaces the running process* — fine for the one-shot
`myogait setup-sapiens2` CLI it was written for, fatal if triggered inside
this app's own long-lived, multi-session Streamlit server. Never set that
variable for this app; `setup_gpu.py` runs before the server ever starts, so
there is no live process for the same risk to apply to.

**Windows long paths.** Confirmed on real hardware while building this: even
the plain CPU `torch` wheel can fail to install with `OSError: [WinError
206] ... path too long` — recent `torch` releases (2.13.0, tried here) ship
third-party license files nested deep enough
(`.../kineto/libkineto/.../prometheus-cpp/.../civetweb/examples/rest/...`,
a profiler-tracing dependency) to overflow Windows' 260-character `MAX_PATH`
the moment the venv itself sits at a long path, which every one of this
repo's own directories does. Two independent fixes exist, and `setup_gpu.py`
uses the first one automatically for the XPU path:

1. **Pin an older torch build.** `2.6.0` (+ matching `torchvision==0.21.0`)
   does not carry that nested dependency chain and installs clean at any
   path length, no registry change needed — recovered from this machine's
   own PowerShell history, which showed a short-lived conda environment
   (`sapiens_intel_env`) running exactly this combination successfully
   before this repo's `.venv` ever existed. `setup_gpu.py`'s XPU branch
   installs this exact pin (`--ignore-installed --no-deps`, which overlays
   in place — `--force-reinstall`'s uninstall-then-install sequence fails
   outright if anything already using torch, e.g. this app's own running
   preview server, has its `.pyd` files open).
2. **Enable Windows long paths system-wide** (needs Administrator; fixes
   every path-length problem, not just this one, so the right call if a
   newer torch is ever required for some other reason):

   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
     -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
   ```

One dead end, for the record: prefixing the interpreter path with `\\?\`
(the Win32 extended-length-path escape) does bypass `MAX_PATH` — the
original `WinError 206` disappears — but pip's own installer then fails one
step later with `OSError: [Errno 22] Invalid argument` on a relative path it
constructs internally (`...site-packages\../../Scripts/readelf.py`): `\\?\`
paths must be fully canonical, no `..` segments, and pip does not know to
avoid emitting one. Not usable from this repo either way.

**Not the same thing as an NPU.** Intel Core Ultra machines also carry a
separate NPU chip ("AI Boost"); PyTorch has no NPU device at all (only
`torch.cuda` and `torch.xpu`), and myogait has no NPU code path anywhere —
`torch.xpu` targets the Arc/Xe *GPU*, not the NPU. There is nothing in this
app or myogait for the NPU to plug into today.

### Model licenses

Every backend above is Apache/MIT-equivalent except two, both from Meta and
both worth reading before enabling them — this app requests their weights
automatically (no separate download step) the first time you pick them, but
does not itself impose any usage restriction beyond what these licenses
already do:

- **Sapiens** (`sapiens-quick/mid/top`) — weights are
  [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/):
  **non-commercial use only**.
- **Sapiens 2** (`sapiens2-quick/mid/top/ultra`) — Meta's own
  [Sapiens2 License](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md),
  broader (research *and* commercial use), but with explicit carve-outs:
  no surveillance or biometric processing, and no "unauthorized or
  unlicensed practice of any profession including but not limited to
  financial, legal, medical/health". Read that clause yourself before
  relying on Sapiens 2 in a clinical or diagnostic setting — this app's own
  position throughout is that its outputs are a research/screening aid, not
  a diagnosis (see the top of this README), which is the reading these
  terms are written to allow, but the call is yours to make for your own
  use, not this document's to make for you.

## <img src="docs/readme/square.svg" width="18" height="18" alt=""> What is in it

Four screens, ordered as a clinician moves through an assessment. The first
two are the clinical path; **Advanced** holds the research depth; **Index**
is the reference.

| Screen | Does |
|---|---|
| **New assessment** | Bring a recording in — a video to extract (runs as a background job, returns a recoverable ticket), a Vicon C3D, or an already-exported pivot JSON — and attach it to a patient. Recent jobs live here. |
| **Analysis** | The clinical read, as five scopes: **Trial Explorer** (every downstream parameter as a control, kinematics / cycles / spatio-temporal / signal quality updating live), **Front / back view** (steps checked by hand on the video, step width, double support, trunk sway, pelvic obliquity), **Video vs markers** (one video+C3D pair, every parameter, the two methods drawn together), **Accuracy vs C3D** (markerless-vs-Vicon agreement, paired automatically by patient), **Export** (the clinical subset: data files, figures, native PDF). |
| **Advanced** | The deep dive: **Patient over time**, **Groups** (One group descriptives / Two groups compared with an adaptive difference test), **Comparator** (sweep one parameter, or compare separate extractions), **Accelerometry** (virtual-sensor biomarkers), **Export** (the full surface — video, video report, MoCap PDF), and, when enabled, **Method validation** (Vicon alignment, the AIM degradation grid). |
| **Index** | Function glossary grounded in myogait's own docstrings, plus task guides. |

## <img src="docs/readme/circle.svg" width="18" height="18" alt=""> Design decisions worth knowing

**Stage caching.** The pipeline is memoised per stage on everything upstream of
it. Moving a cycle duration bound recomputes in ~60 ms instead of ~490 ms,
because the filtering, angles and events above it are reused. Changing the
Butterworth cutoff correctly invalidates the whole chain below it.

**Validated recipe by default, expert settings on request.** The sidebar
shows only the subject and study fields and a one-line statement of the recipe
in force (Sapiens 2, 8 Hz, unscaled angles, Zeni events, direction filter,
atypical cycles excluded), chosen per recording by myogait's own
`detect_recipe`. Every pipeline stage becomes adjustable under *Expert
settings*. Deprecated or experimental corrections (ankle push-off
restoration, LASSO bias corrections) are no longer offered in the interface;
they remain in the myogait API.

**Colour carries one entity per chart.** On the analysis pages that entity is the
side; on the comparator it is the model or method, and the side becomes a facet.
The palette is the validated reference set — it passes the lightness band, chroma
floor, protan/deutan separation, normal-vision floor and contrast checks in both
light and dark mode. Do not substitute hex values without re-running that check.

**Correctness fixes default on, feature toggles default off.** A flexion-positive
sign convention independent of walking direction, and (for a C3D source) an
ankle recomputed from the 3-D marker positions rather than the 2-D sagittal
projection that collapses it, are both on by default — myogait 0.8.0
correctness fixes with no legitimate reason to disable them. The bias
corrections below are the opposite case, and stay off by default for the
reason described next.

**Nothing is kept.** A browser session gets a scratch directory; the only thing
that outlives it is a job ticket, and both are purged on a fixed clock
(`MYOGAIT_APP_RETENTION_HOURS`, default 24). Purging runs at startup, then
hourly while the app is used, and from a button on **New assessment**, and the retention rule is stated in the interface rather
than applied silently.

## <img src="docs/readme/triangle.svg" width="18" height="18" alt=""> Reproducibility for a study

The default dependency uses the current `myogait` development branch. That is
useful for app development, but a study should pin the exact myogait tag or Git
commit it used and retain its virtual environment (or a lock file). Every export
also includes a `*.provenance.json` sidecar, or `provenance.json` in a ZIP bundle,
recording Python/package versions and the complete pipeline configuration.

## <img src="docs/readme/bar.svg" width="18" height="18" alt=""> Configuration

All settings are environment variables, so the same code runs on a laptop and on
the lab server.

| Variable | Default | Purpose |
|---|---|---|
| `MYOGAIT_APP_WORKSPACE` | system temp | Where uploads, jobs and outputs live. |
| `MYOGAIT_APP_RETENTION_HOURS` | `24` | Purge window. |
| `MYOGAIT_APP_MAX_UPLOAD_MB` | `2048` | Must match `.streamlit/config.toml` and nginx. |
| `MYOGAIT_APP_INMEMORY_WARN_MB` | `512` | Suggest the local watch directory above this browser-upload size. |
| `MYOGAIT_APP_VICON_ROOT` | unset | Local root for standard VICON trial selection. |
| `MYOGAIT_APP_MAX_JOBS` | `1` | Concurrent extractions. Raising it needs no code change. |
| `MYOGAIT_APP_WATCH_DIR` | unset | Server-side drop folder, so a 2 GB file can arrive over SMB/scp instead of the browser uploader. |
| `MYOGAIT_APP_EXPERIMENTAL` | `true` | Show the VICON/AIM page. |
| `MYOGAIT_APP_SHOW_CODE` | `true` | Show the reproducibility panel. |
| `MYOGAIT_APP_NAME` / `MYOGAIT_APP_LOGO` | neutral | Branding. See below. |

## <img src="docs/readme/square.svg" width="18" height="18" alt=""> Deployment

`deploy/` holds an nginx location block and a systemd unit for running this
behind a reverse proxy. The one thing that needs raising from the defaults:
2 GB uploads need `client_max_body_size 2048m` and raised timeouts — left at the
nginx default, every video upload fails with a 413 before Streamlit sees it.

```bash
sudo cp deploy/app-myogait.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now app-myogait
```

## <img src="docs/readme/circle.svg" width="18" height="18" alt=""> Branding

The identity is deliberately neutral. Everything a rebrand touches lives in
`myogait_app/branding.py` — app name, tagline, logo, and the palette. Set
`MYOGAIT_APP_NAME` and `MYOGAIT_APP_LOGO` for the quick version, or edit the
dataclass for a full one. No colour or label is hardcoded anywhere else.

## <img src="docs/readme/triangle.svg" width="18" height="18" alt=""> Layout

```
app.py                     entry point and page routing
myogait_app/
  settings.py              environment-driven configuration
  branding.py              identity and the validated palette
  runtime.py               probes myogait/gaitkit version, device, backends, features
  storage.py               ephemeral workspaces, job tickets, purge
  jobs.py                  background extraction pool (Streamlit-free, testable)
  pipeline.py              staged engine with per-stage memoisation
  codegen.py               Python / YAML / CLI generation
  marker_presets.py        C3D marker-convention detection and fallback
  c3d_utils.py             pre-0.8.0 C3D aspect-ratio compatibility shim
  calibration.py           multi-segment pixel/mm calibration cross-check
  glossary.py              myogait function reference for tooltips and the Index page
  demo.py                  synthetic dataset (dev/test fixture, not wired into the UI)
  charts/                  Plotly theme and figures
  ui/                      Streamlit pages
deploy/                    nginx + systemd
```

## <img src="docs/readme/bar.svg" width="18" height="18" alt=""> Author

Developed by Romain Feigean, lead researcher at Assistmyo · NeuPEL · Institut
de Myologie. Built on [myogait](https://github.com/IDMDataHub/myogait) and
[gaitkit](https://github.com/IDMDataHub/gaitkit) by Frédéric Fer, developed
separately from this application. See [**CHANGELOG.md**](CHANGELOG.md) for
what changed and why, credited by contributor.

## <img src="docs/readme/square.svg" width="18" height="18" alt=""> Citation

If you use the application in your research, please cite it together with
myogait (see [`CITATION.cff`](CITATION.cff) and
[myogait's citation](https://github.com/IDMDataHub/myogait#citation)).

## <img src="docs/readme/circle.svg" width="18" height="18" alt=""> Contributing

Bug reports, questions and pull requests are welcome — see
[CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

## <img src="docs/readme/triangle.svg" width="18" height="18" alt=""> License

[MIT](LICENSE), also matching myogait's and gaitkit's own licensing.
