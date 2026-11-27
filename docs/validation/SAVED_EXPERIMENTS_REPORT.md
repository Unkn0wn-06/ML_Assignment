# Saved experiments and offline presentation

The four-fold pilot reopened in **0.590 seconds** from clicking **Load Experiment** to seeing its joint benchmark in local Edge with Streamlit already running. This is a single observed load on this computer. Python startup, server startup and subsequent chart rendering are separate costs.

## Local inventory

| Entry | Recorded evidence | Library size |
| --- | --- | ---: |
| four-pilot-65897d71c7b9 | 48 controller checkpoints, 576 evaluation episodes, four folds and seeds 42 and 43 | 2.17 MiB |
| four-pilot-d44cd0c7f819 | Earlier pilot artifact with its own code-and-data signature, 48 checkpoints and 576 episodes | 2.17 MiB |
| single-smoke-af7f0f0d1948 | Six checkpoints, one fold, 72 episodes | 0.24 MiB |
| Cooling action validation | One-step forecasts, multi-step historical forecasts, action pulses and supply lags | 1.39 MiB |
| Recorded AAU cooling replay | New MB-01 demonstration, seed 42, rule-based and fixed-setpoint, 24 episodes and 1,200 recorded steps | 3.42 MiB |

Historical controller checkpoints contain numerical results, exposure, duration and learning history where applicable. They omit per-step actions, initial observation snapshots and trained model objects. Both pilots describe closely related runs. Treating them as independent replications would overstate the evidence. The validation study has its own library entry because its diagnostic rollouts come from a separate experiment.

For the primary pilot, PPO reduced mean facility power by 0.502385% relative to rule-based. **No controller passed** the joint requirement of at least 1% lower power with neither safety measure increasing. The benchmark table and every imported report CSV were checked byte-for-byte against the source files. Historical input manifests combine code and dataset hashes and omit a separate dataset fingerprint, precise Git state and authoritative start/finish timestamps. Historical filesystem times and library registration times should be interpreted accordingly.

## Storage and restoration

Each experiment has a schema-versioned JSON record and CSV tables. Atomic replacements preserve completed writes. The dashboard saves per-controller, per-seed records incrementally. An unfinished dashboard run can be resumed using its ID with the same data, settings and source version. Batch runs retain their existing checkpoint mechanism and deterministic ID. Dashboard runs use fresh IDs even when their names match. The library defaults to `artifacts/saved_experiments` and follows `COOLING_RL_LIBRARY` when set.

New dashboard and balanced runs preserve the AAU observations used to recover each matched initial state. The replay then consumes only stored steps, including early endings. New diagnostic archives include prediction errors, per-scenario errors, prediction pairs, available feature importances, action sensitivity and a fixed grid of PUE predictions. Multi-step diagnostics are recorded by the separate validation runner. The standalone training script preserves its own metrics and measured training exposure. Research-only computations outside the saved grids still require the original fitted model.

New CLI runs accept `--experiment-name` and `--no-save`. The controller and balanced runners also support `--save-checkpoints`. In the dashboard select **Keep trained model checkpoints** to include them. Presentation exports exclude model objects. Full research exports include available checkpoints. For trusted research use, `load_trusted_checkpoint(id, filename, trusted=True)` is an explicit Python operation. Stable-Baselines3 ZIP files additionally require the recorded algorithm. The dashboard never invokes this loader. Imported results are data, and a package checksum verifies file integrity only.

ZIP import checks schema, required manifests, identity, duplicate IDs and entries, file checksums, flat allowed filenames and an expanded size limit of 512 MiB. Imported tables are staged before registration. A presentation computer needs this application and installed UI dependencies. The recorded replay includes its source snapshot and the application bundles the viewer assets. The historical pilots can be presented without the original AAU folder.

## Verification and progress

- [x] Verified a clean balanced worktree at `ee65e7a` before editing. The other visible project chat was idle.
- [x] Imported the historical balanced reports and separate model validation. Created a small real replay for the 3D demonstration.
- [x] Tested persistence, unique IDs, full-precision values, checkpoint exclusion, malformed and incompatible packages, incomplete status, balanced-run resume, and saved views with fitting and prediction replaced by functions that raise errors.
- [x] Exercised library search/selection, pilot load, comparison, diagnostics availability, replay controller selection and timeline in the real application. Restarted the server and browser, confirmed default presentation loading, then exported and imported the pilot into an empty library and compared all CSV bytes.
- [x] Ran the existing and new automated tests and Ruff. The suite passed 36 tests with one Windows CPU-detection warning. Ruff passed.
- [ ] The comprehensive training study and external validation remain future work.

The six screenshots show the running application. [Library](saved/library.png) · [Pilot overview](saved/overview.png) · [Controller comparison](saved/controllers.png) · [Recorded 3D replay](saved/replay.png) · [Presentation after restart](saved/presentation.png) · [Cross-experiment comparison](saved/cross-comparison.png).

## Files and reproducibility

The changes cover `app.py`, `src/data_centre_rl/experiment_store.py`, `ui/experiment_library.py`, `ui/balanced.py`, `ui/room3d.py`, `ui/static/viewer.html`, the balanced, standalone and cooling-action validation runners, the historical import script, the browser verification script, two saved-experiment test modules, README, project guidance and this report with its screenshots. Generated tables, ZIPs and model checkpoints stay in ignored artifact directories.

From the balanced worktree, use the PowerShell launch instructions in the [README](../../README.md). To repeat the browser verification, install Playwright and local Edge and run `python scripts/verify_saved_dashboard.py` with the entries listed above present. It exercises temporary copies of the library so the presentation defaults in the real library stay under the presenter’s control.
