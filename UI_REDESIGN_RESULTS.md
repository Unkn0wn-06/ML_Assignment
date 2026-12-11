# Data Centre Cooling Control dashboard

Home opens a real deadline replay. Select a peer in **Compare with** to see both controllers on the same clock. The room depicts the primary controller. The comparison panel shows power, outlet and supply temperatures, PUE, action, thermal status and signed A minus B differences. The overlay uses the recorded outlet limit. The replay stops at the end and Reset returns to the measured initial state.

## Launch

From PowerShell in the balanced checkout:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m streamlit run app.py
```

## Navigation and preservation checklist

| Page or workspace | Capabilities | Screenshot |
|---|---|---|
| Home | Deadline, research and saved sources; recorded initial state; episode KPIs; schematic rack inspection; 3D, plan and loop modes; matched A/B replay. Existing research surface, scenario heatmap, trade-off and episode charts remain under research analysis. | [Home](artifacts/ui_redesign/20261208/home.png) · [A/B](artifacts/ui_redesign/20261208/home_compare.png) |
| Dataset & Surrogate | AAU inventory, configurations, loads, missing/duplicate counts, source filtering and downloads, supply distribution, time series, grouped V2 allocation and recorded error tables. | [Dataset](artifacts/ui_redesign/20261208/dataset.png) |
| Controllers | Seven canonical controllers, readiness, actual final checkpoint counts, action mapping, reward and termination, fixed-target and legacy behavior. | [Controllers](artifacts/ui_redesign/20261208/controllers.png) |
| Training | Recorded duration, schedule and learning-rate studies; tabular learning histories and seed spread; deep fit counters and elapsed time; saved settings and checkpoint inventory. The research settings expander retains budgets, seeds, autosave and resume. Training and historical four-fold execution require explicit confirmation. | [Training](artifacts/ui_redesign/20261208/training.png) |
| Compare | Controller, partition, fold, seed and metric selection; run-level benchmark counts, filtered and full exports, episode outcomes and final policy inference timing. Separate research and compatible saved-result comparisons. | [Development](artifacts/ui_redesign/20261208/compare_development.png) · [Final](artifacts/ui_redesign/20261208/compare_final.png) |
| Diagnostics | Saved one-step and recursive errors, support and clipping, pulse and PUE checks, aliasing; recorded episode safety timelines and events. Fitted research contexts retain prediction scatter and feature importance. Cross-model research fitting now requires a button press. | [Diagnostics](artifacts/ui_redesign/20261208/diagnostics.png) |
| About | Measurement, simulation and evaluation architecture; limitations, launch command and downloadable technical documentation. | [About](artifacts/ui_redesign/20261208/about.png) |
| Saved Experiments | Existing search, filters, metadata, comparison, replay, import/export, management and Presentation Mode. Uses the existing storage format. | [Library](artifacts/ui_redesign/20261208/saved_experiments.png) |

## State and provenance

`active_page` and `library_workspace` select navigation. `view_selections` retains Home source and replay selections independently of temporary widget keys. `saved_id` identifies the loaded experiment. `applied_draft`, the research context and recorded outlet limit distinguish the last execution from edits in the sidebar.

Home verifies the selected deadline episode and trajectory against the run manifest, and checks the raw scenario and frozen protocol against the recorded hashes. A peer must share its partition, fold, run settings, scenario, seed, episode, start row and horizon. Duplicate steps and mismatched overlapping exogenous inlet or IT values disqualify a pair. The initial state is drawn from the same source row. Early-ending traces leave subsequent readings unavailable. Navigating away recreates the iframe and resets playback. The saved source selections remain available.

Home episode KPIs describe the selected episode. The live panel describes the selected step. Compare uses the selected set of controller/fold/seed runs and its own denominators. Hysteresis is the reference. The complete development table contains 25 passing runs out of 84; final evaluation contains zero out of 21. Policy-only inference is a separate timing measurement on final policies. The mockups supplied layout guidance only.

## Verification

- **79 tests passed** in 37.86 seconds, with one Windows core-discovery warning. Ruff and the Git whitespace check passed. The whitespace check caught Windows line endings in the embedded HTML and passed after normalization. [Test log](artifacts/ui_redesign/20261208/pytest.log) · [Ruff](artifacts/ui_redesign/20261208/ruff.log) · [Whitespace](artifacts/ui_redesign/20261208/whitespace.log)
- Headless Edge exercised all seven pages, both verified partitions, controller filtering and CSV download, real peer changes, playback, reset, pause at the end, plan/loop/3D switching and the saved workspace. Isolated in-memory browser fixtures exercised a shorter terminated trace and the WebGL fallback. Presentation Mode used a temporary copy of a saved record. [Browser log](artifacts/ui_redesign/20261208/browser_final.log)
- Compared 764 pre-edit file digests and independently checked 156 deadline payloads against their run manifests. All matched. The protected set includes source data, study and saved-experiment metadata and verified result tables. [Integrity results](artifacts/ui_redesign/20261208/integrity.json)
- The browser checks exercised read-only paths. Dataset training, expensive research fitting, comprehensive batch execution, permanent deletion, and live import/export round trips were outside the browser exercise. Existing regression tests cover synthetic research and saved-package behavior. Thermal safety and artifact integrity are distinct.

## Files and restoration

Changes are in `app.py`, `.streamlit/config.toml`, `ui/evidence.py`, `ui/theme.py`, `ui/room3d.py`, `ui/experiment_library.py`, `ui/balanced.py` and the local viewer HTML, CSS, room and replay JavaScript. Capture tooling is under `scripts/`. Dashboard regression additions are in `tests/test_dashboard_session.py` and `tests/test_ui_evidence.py`. Research backend files and the bundled Three.js library were outside the edit set.

The [pre-edit backup](../ui_redesign_backup_20261208.zip) contains the working versions of the app, UI, configuration, scripts and tests, including pre-existing uncommitted edits. To restore selectively, extract the archive to a temporary folder and copy the desired originals back to matching relative paths. New files have no pre-edit counterpart. [Initial Git state](artifacts/ui_redesign/20261208/initial_git.txt)

## Known limitations

- Rack colors illustrate averaged conditions. Cooling-only power, independent actuator measurements and individual rack temperatures are unavailable.
- Deadline deep-RL artifacts contain counters and timings. Per-transition learning histories can only be shown for runs that exported them. Deadline replay availability varies by partition and controller; historical saved records remain accessible through the library.
- The embedded viewer uses the existing Streamlit HTML component, which emitted a deprecation notice during verification. Current playback and browser interaction passed on the installed version.
