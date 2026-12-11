# Data Centre Cooling Control

A Streamlit dashboard for reinforcement learning in a data-driven cooling simulator. The reference evaluation compares seven controllers using matched starts, a 50-step horizon and a 29 °C outlet limit. The development results cover four grouped V2 folds (84 matched run records). The final evaluation uses the four 100% load scenarios (21 records). All final episodes completed. Zero final runs met the combined 1% savings and thermal-safety benchmark. [Results and limitations](DEADLINE_COMPLETION_RESULTS.md) · [Project guidance](PROJECT_GUIDANCE.md)

## Install and launch on Windows

From the repository root, use Python 3.10 or newer. The reference run used Python 3.14. Create a virtual environment and install the UI. The same interpreter must launch Streamlit.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e ".[ui,dev]"
$env:PYTHONPATH = (Resolve-Path .\src).Path
```

Install the companion archive below before opening the dashboard. Then run:

```powershell
& $python -m streamlit run app.py
```

The dashboard opens a recorded episode. Choose a comparison controller on Home to synchronise playback. To enable user-initiated DQN/PPO research runs, install `.[ui,dev,deep-rl]` in the same environment. The neural trainers use Stable-Baselines3 and PyTorch. Recorded results and replay use data tables. Scientific figure scripts also use Matplotlib. The browser capture scripts use Playwright and a local Microsoft Edge installation.

## Install recorded results without training

Distribute **ML_Assignment-artifacts.zip** alongside this source revision. From a fresh checkout, extract it directly into the repository root. Substitute the actual archive location.

```powershell
$bundle = Join-Path $env:USERPROFILE 'Downloads\ML_Assignment-artifacts.zip'
Expand-Archive -LiteralPath $bundle -DestinationPath .
& $python -c "import hashlib,json,pathlib; p=pathlib.Path; manifest=json.loads(p('artifacts/submission_sha256.json').read_bytes()); bad=[k for k,v in manifest.items() if not p(k).is_file() or hashlib.sha256(p(k).read_bytes()).hexdigest()!=v]; print(len(manifest),'files checked, mismatches:',bad); raise SystemExit(bool(bad))"
```

| Local inputs omitted by Git | What the companion archive provides |
|---|---|
| `data/raw/AAU/` | 16 original scenario CSVs, needed for the initial replay state and Dataset page |
| `artifacts/deadline/` | Frozen settings, integrity records, replay trajectories, verified summaries, timings and final/development checkpoints |
| `artifacts/saved_experiments/` | The 48 verified historical control records and their recorded checkpoints where applicable, demonstration records and the presentation preference |
| Other `artifacts/` subdirectories | Diagnostic evidence and helper scripts, study summaries, reference control manifest, balanced results, presentation packages and UI evidence |

Git also ignores `data/processed/`, `results/`, and `*.joblib`. Neural ZIP checkpoints are excluded through their enclosing `artifacts/` directory. The dashboard can display saved outcomes without loading a checkpoint. The bundle contains selected study records; the full historical experiment library remains on the reference machine. On that machine, recreate the bundle with `python scripts/package_submission.py <new-zip-path>`. The original AAU archive alone restores measurements, while recorded results require the companion files.

## Dashboard pages

| Page | Use |
|---|---|
| Home | Inspect a recorded episode in 3D, plan or loop view. Scrub the shared A/B clock and compare power, supply, outlet, PUE and action. |
| Dataset & Surrogate | Inspect AAU measurements, grouped validation folds and saved prediction errors. |
| Controllers | Inspect policy definitions, dependency availability, action mapping and checkpoint coverage. |
| Training | View recorded histories, coverage, training budgets, timings and historical balanced allocations. Research execution uses the settings and confirmation in the sidebar. |
| Compare | Filter verified development or final runs by controller, fold and seed. Inspect qualification counts, metrics and exports. |
| Diagnostics | Inspect thermal events, surrogate errors, support, command response and state aggregation. |
| About | Review the measurement-to-evaluation workflow, limitations and reproduction instructions. |

The seven controllers are fixed setpoint (20 °C), rule-based with hysteresis, rule-based without hysteresis, Q-Learning, SARSA, DQN and PPO. **Saved Experiments** and **Presentation Mode** are available in the sidebar. [UI report and screenshots](UI_REDESIGN_RESULTS.md)

## Historical mixed-balanced protocol

The earlier mixed-balanced evaluation measures how a controller behaves on unseen **configuration and load combinations**. Each combination holds out one complete file in every configuration and every load. Train on 12 scenarios and test on four. The high-load-only and configuration-only splits remain supplementary stress tests. [Allocations, pilot results and checklist](docs/validation/BALANCED_SCENARIO_REPORT.md) · [Cooling action validation](docs/validation/COOLING_ACTION_REPORT.md).

From this worktree in PowerShell, after installing the dependencies below and preparing the AAU files:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = "1"
python -m pytest -q
python scripts/validate_cooling_actions.py
python scripts/run_balanced_experiments.py --mode single --budget smoke
python scripts/run_balanced_experiments.py --mode four --budget pilot --seeds 42 43
```

The runner prints the output directory under `artifacts/balanced_experiments`. Pass that directory to `python scripts/report_balanced_results.py <run-directory>` to reproduce the pilot report. Each completed controller/split/seed is an atomic checkpoint. Repeating the same command reuses completed runs and regenerates the CSV summaries. An interrupted individual training run restarts from its seed. Separate run IDs isolate different data, source code and settings. Per-episode energy uses the verified two-minute interval. The grouped files contain mean, standard deviation, median, minimum and maximum. The numerically desirable extreme depends on the metric.

In the dashboard select **Mixed Balanced Scenarios**, then open **Training → Balanced allocation and validation results**. The allocation selector previews the chosen combination and controls the interactive viewer. Four-fold mode also provides a separate pilot launch button. Comprehensive mode previews the plan and saved results. A full job requires approval and a separate command. Once approved, the reference-model command is `python scripts/run_balanced_experiments.py --mode all --budget full --variant levels --launch-comprehensive`. Its default seeds are 42–46. Use `--variant deltas` or `--variant monotone` for independently approved additional simulators.

### Reading a run

The default limit is 29 °C with a 28 °C warning. This is an assignment assumption informed by the AAU outlet distribution. Eligible starts have at least one future row and an outlet at or below the limit. The simulator prefers starts with a full horizon. Infeasible scenarios are listed separately. Mild violations continue to accrue penalties. Compare violation rates alongside peak temperature and episode length.

For generalisation results, hold out the 100% loads or one configuration. In **All scenarios**, both error series use the fitting rows. The sensitivity bars perturb each evaluated scenario's median state by ±0.5 °C, bounded to the training range. Small responses indicate limited opportunity for simulated optimisation. Paired savings compare mean power on matched full-horizon episodes and include the difference in violation probability. Increase consecutive seeds to display training variability.

### Using the viewer

Choose **3D** to orbit the room by dragging and zoom with the wheel. **Plan** looks straight down on the same equipment. Select a zone marker to pin its schematic readings. The left rail resets the camera, hides the legends or opens the inspector. On narrow screens the inspector opens as a drawer.

**Loop** follows the blue supply and red return circuits. Temperature labels track the selected step. The histogram uses observed AAU rows from the selected scenario. Configuration summaries pool the selected controller's evaluated episodes across loads and seeds. A missing configuration is labelled explicitly.

Scrub from step zero (the recorded initial state) to the last executed step. The end chip gives the requested horizon. Play animates the readings at the selected speed. Switch on **Compare** to inspect the other controller at the same scenario, initial row, seed and step. The inspector marks where a shorter comparison episode ends.

Rack placement, gradients and zone markers are schematic. Every zone displays the same underlying readings. AAU provides IT and total facility power; it does not separately meter cooling power.

### Episode and simulator comparison

The headline violation rate counts **episodes with any positive outlet excess divided by evaluated episodes**. Steps survived counts executed transitions including the terminal one. Survival fraction divides that count by the requested horizon. The descriptive violating-step share uses a different denominator (executed steps). Replays distinguish violation, horizon and source-data exhaustion, and retain the pre-action decision reason and matched starting row.

The level forest is the default reference. The delta forest learns next-minus-current outlet and return temperatures and converts them back to levels. Monotone boosting constrains those two predictions to be non-decreasing with supply temperature, an explicit physical assumption. All three leave power and efficiency unconstrained. Select a variant in the sidebar and inspect held-out error, sensitivity and power-sign flags in Diagnostics.

With `legacy_termination=false`, outlet excess incurs a quadratic penalty every step. Only excess strictly above `termination_excess` (1.5 °C) terminates early. The final reward includes `termination_penalty_per_step × remaining steps`. With the default null setting, this rate is the ceiling of the sum of weighted training maxima for power and PUE. The run records the rate. Legacy termination stops at the first positive excess and omits the remaining-step charge. Return per step includes every penalty. Degree-steps sum positive temperature excess across observed steps.

The 162-state safety encoder combines six outlet safety margins, three outlet trends, three supply positions within training bounds, and the previous action. Episodes start with flat trend and maintain. Advanced settings expose the legacy five-bin discretiser, learning rate (0.1), discount (0.9), and exploration schedule (1 to 0.05 over the first 60% of 300 episodes). Evaluation requires ten visits per state-action pair. Without a trusted action the policy maintains. Trusted maintain wins within the greater of 0.05 and 2% of the best trusted Q-value magnitude.

The rule-based controller enters decrease at the lower threshold or increase at the warning threshold. It releases 0.5 °C inside each threshold and holds changes for five steps. At 0.25 °C below the limit or hotter, increasing cooling takes priority. Advanced options adjust hold and release. Select **Rule-based (no hysteresis)** for the original threshold controller.

Reproduce the [held-out comparison](docs/ui/REPORT.md) with `python scripts/verify_variants.py`. It compares both termination rules and both encoders with matched seeds 42–44.

## Present a saved experiment

From PowerShell in the balanced worktree, launch the dashboard with the local project modules.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m streamlit run app.py
```

Open **Saved Experiments**, select **four-pilot-65897d71c7b9** and click **Load Experiment** for the four-fold findings. For the interactive room, choose **Recorded AAU cooling replay**. Turn on **Presentation Mode** and select a default experiment. The next launch opens that result automatically. Turn the switch off to return to research.

Results live under `artifacts/saved_experiments/`. Set `COOLING_RL_LIBRARY` before launch to use a different library. On a fresh checkout with the original balanced artifacts, run `python scripts/import_existing_experiments.py` once. A checkout from Git alone contains the application and screenshots.

To transfer a run, choose **Presentation** and **Export experiment**. On the other computer, install this revision with its UI dependencies, open **Saved Experiments** in research mode, select the ZIP and click **Import package**. Choose **Full research** when you also need available trained checkpoints. Presentation uses local files and the bundled 3D viewer. Original AAU files are needed to train again. The [validation report and screenshots](docs/validation/SAVED_EXPERIMENTS_REPORT.md) describe historical coverage.

## Safety and scientific limits

The AAU CSVs contain observations, not explicit cooling-control actions. The environment is therefore a learned counterfactual approximation. Interpret its policies as experimental recommendations only. Keep cooling setpoint and outlet-temperature constraints enabled, report violations separately from reward, and validate every result on held-out configuration/load scenarios.

