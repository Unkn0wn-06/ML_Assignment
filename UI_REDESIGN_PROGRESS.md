# UI redesign progress

Balanced checkout, feature/mixed-balanced-scenario-training. Pre-existing work remains in place. See artifacts/ui_redesign/20261208/initial_git.txt for the initial status. Backup is ../ui_redesign_backup_20261208.zip. Restore selected entries by extracting to a temporary directory and copying the desired originals back to the same relative paths.

- Viewer and episode analysis → Home
- AAU inspection and validation → Dataset & Surrogate
- Registry and methodology → Controllers
- Explicit research execution and historical allocation → Training
- Verified aggregates and research comparisons → Compare
- Errors, safety and sensitivity → Diagnostics
- Protocol, limitations and reproduction → About
- Saved Experiments and Presentation Mode retain their own workspace.

Stage A inventory and backup complete. Next: build navigation and matched replay.
Stages A–C implemented. Seven conditional pages reuse the existing research execution, saved workspace and viewer. Home verifies episode/source files and freezes the real A/B comparison on identity and exogenous matching. Next: browser playback, page and filter checks, regression suite and evidence.
Stage D complete. All seven destinations, saved workspace, both partitions, matched playback, unequal lengths and fallback verified. Final suite: 79 passed, one warning; Ruff and Git whitespace passed. Protected checks: 764 baseline files and 156 deadline payloads matched. Screenshots/logs: artifacts/ui_redesign/20261208. Report: UI_REDESIGN_RESULTS.md. No pending execution stage. Launch from this checkout with python -m streamlit run app.py.
