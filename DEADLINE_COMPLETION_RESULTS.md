# Deadline completion results

## Execution

All seven controllers were evaluated against the hysteresis reference on matched starts. Historical V2 records supplied 24 tabular runs and 24 rule controls after checksum and configuration verification. The new development runs covered 12 DQN, 12 PPO and 12 fixed-target evaluations. Selection included all seven for coverage and was frozen before opening the four full-load files. An aligned-trace audit found no identical development/final measurement channels across partitions. Historical project documentation had already reported full-load results, so the final split is not a prospectively unseen external dataset.

The fixed policy uses a global 20 °C target and approaches the closest reachable setting in 0.5 °C steps. Before this study it held the episode's initial setting. Old pickled fixed policies retain that behavior. The 29 °C limit, refined termination, original reward, safe starts, 50-step horizon and seeds 42–44 apply throughout. The RF levels simulator uses 50 trees and seed 42. Its use is confined to comparative simulation. At final evaluation 100% load exceeds the largest development load (75%); absolute outcomes and counterfactual savings are extrapolations.

## Compute and verification

DQN used a 0.001 learning rate, batch 64, buffer 20,000, learning starts at 500 and target interval 250. PPO used 0.0003, rollout 256 and minibatch 64. Other settings follow the installed Stable-Baselines3 defaults. Requested transitions per main fit were 50,000. DQN completed 50,000, PPO completed 50,176 due to rollout batching. Both smoke tests used 1,024 steps, performed optimizer updates, reloaded checkpoints and evaluated from matched starts. Per-run counters include episodes that executed at least one step. Neural policies use deterministic inference.

All 76 tests passed, with one Windows core-discovery warning. See [test log](artifacts/deadline/test.log). [Phase 6B.2R](docs/validation/TRAINING_DURATION_PHASE_6B_2R.md) documents the diagnostic suite, measurements, support limits and reproduction commands.

## Development

Fixed setpoint had the largest mean simulated saving (1.26%). 25 controller/fold/seed comparisons met the full benchmark. Steps above 29 °C for Fixed setpoint: 0.11%, versus 0.00% for hysteresis.

The hysteresis reference has 108 episode records and 60 distinct fold/scenario/start rows. Adjacent seeds deliberately reuse some starts under the historical protocol. Fold and seed summaries describe variability and do not constitute independent replications.

84 controller/fold/seed records, 756 evaluated episodes. Total neural training time 30.9 minutes, 1,202,112 transitions and 242,580 optimizer updates. Times include machine contention. The pass count applies the ≥1% power criterion with non-worsening episode and pooled step violations, serious terminations and completion. Percent savings are episode-weighted within a run and equally weighted across runs.

| controller | mean_power_kw | power_saving_pct | mean_pue | max_outlet_c | pooled_violating_step_pct | completion_pct | passing_runs | runs |
|---|---|---|---|---|---|---|---|---|
| DQN | 1.963 | 0.469 | 2.505 | 29.036 | 0.019 | 100.000 | 4 | 12 |
| Fixed setpoint | 1.947 | 1.255 | 2.471 | 29.043 | 0.111 | 100.000 | 6 | 12 |
| PPO | 1.963 | 0.477 | 2.472 | 29.036 | 0.056 | 100.000 | 3 | 12 |
| Q-Learning | 1.952 | 1.005 | 2.488 | 28.995 | 0.000 | 100.000 | 6 | 12 |
| Rule-based | 1.972 | 0.000 | 2.499 | 28.963 | 0.000 | 100.000 | 0 | 12 |
| Rule-based (no hysteresis) | 1.967 | 0.235 | 2.493 | 28.963 | 0.000 | 100.000 | 0 | 12 |
| SARSA | 1.957 | 0.790 | 2.483 | 29.000 | 0.019 | 100.000 | 6 | 12 |

| controller | mean_outlet_c | episode_violation_pct | switching_rate | reward_per_step | training_seconds | evaluation_seconds |
|---|---|---|---|---|---|---|
| DQN | 26.983 | 0.926 | 0.096 | -3.221 | 69.302 | 0.265 |
| Fixed setpoint | 27.216 | 4.630 | 0.019 | -3.185 | 0.000 | 0.170 |
| PPO | 26.925 | 2.778 | 0.016 | -3.200 | 85.264 | 0.401 |
| Q-Learning | 27.099 | 0.000 | 0.248 | -3.209 | 16.892 | 0.198 |
| Rule-based | 27.007 | 0.000 | 0.022 | -3.223 | 0.001 | 0.224 |
| Rule-based (no hysteresis) | 27.027 | 0.000 | 0.074 | -3.218 | 0.001 | 0.223 |
| SARSA | 27.063 | 0.926 | 0.297 | -3.213 | 15.968 | 0.201 |

![Simulated development savings](artifacts/deadline/results/development/power.png)

[Per-run metrics and counters](artifacts/deadline/results/development/runs.csv) · [Per-fold means](artifacts/deadline/results/development/fold.csv) · [Per-seed means](artifacts/deadline/results/development/seed.csv) · [Episode records and start rows](artifacts/deadline/results/development/episodes.csv).

## Final

Fixed setpoint had the largest mean simulated saving (0.56%). 0 controller/fold/seed comparisons met the full benchmark. Steps above 29 °C for Fixed setpoint: 5.11%, versus 0.56% for hysteresis.

The hysteresis reference has 36 episode records and 20 distinct fold/scenario/start rows. Adjacent seeds deliberately reuse some starts under the historical protocol. Fold and seed summaries describe variability and do not constitute independent replications.

21 controller/fold/seed records, 252 evaluated episodes. Total neural training time 8.8 minutes, 300,528 transitions and 60,645 optimizer updates. Times include machine contention. The pass count applies the ≥1% power criterion with non-worsening episode and pooled step violations, serious terminations and completion. Percent savings are episode-weighted within a run and equally weighted across runs.

| controller | mean_power_kw | power_saving_pct | mean_pue | max_outlet_c | pooled_violating_step_pct | completion_pct | passing_runs | runs |
|---|---|---|---|---|---|---|---|---|
| DQN | 2.076 | 0.387 | 2.495 | 29.252 | 3.833 | 100.000 | 0 | 3 |
| Fixed setpoint | 2.073 | 0.561 | 2.452 | 29.156 | 5.111 | 100.000 | 0 | 3 |
| PPO | 2.084 | 0.009 | 2.505 | 29.206 | 2.500 | 100.000 | 0 | 3 |
| Q-Learning | 2.082 | 0.117 | 2.460 | 29.270 | 3.833 | 100.000 | 0 | 3 |
| Rule-based | 2.085 | 0.000 | 2.500 | 29.105 | 0.556 | 100.000 | 0 | 3 |
| Rule-based (no hysteresis) | 2.081 | 0.173 | 2.494 | 29.105 | 0.556 | 100.000 | 0 | 3 |
| SARSA | 2.082 | 0.139 | 2.464 | 29.145 | 4.222 | 100.000 | 0 | 3 |

| controller | mean_outlet_c | episode_violation_pct | switching_rate | reward_per_step | training_seconds | evaluation_seconds |
|---|---|---|---|---|---|---|
| DQN | 27.315 | 22.222 | 0.357 | -3.346 | 78.414 | 0.440 |
| Fixed setpoint | 27.581 | 25.000 | 0.020 | -3.305 | 0.000 | 0.276 |
| PPO | 27.235 | 19.444 | 0.013 | -3.340 | 96.653 | 0.533 |
| Q-Learning | 27.557 | 22.222 | 0.338 | -3.332 | 18.020 | 0.329 |
| Rule-based | 27.294 | 13.889 | 0.003 | -3.336 | 0.000 | 0.213 |
| Rule-based (no hysteresis) | 27.309 | 13.889 | 0.011 | -3.330 | 0.000 | 0.209 |
| SARSA | 27.581 | 22.222 | 0.429 | -3.338 | 20.609 | 0.262 |

![Simulated final savings](artifacts/deadline/results/final/power.png)

[Per-run metrics and counters](artifacts/deadline/results/final/runs.csv) · [Per-fold means](artifacts/deadline/results/final/fold.csv) · [Per-seed means](artifacts/deadline/results/final/seed.csv) · [Episode records and start rows](artifacts/deadline/results/final/episodes.csv).

## Inference and evidence

Mean CPU policy-only time in microseconds per observation on the same 173 development observations, one warm-up per policy and three final seeds. Evaluation seconds above also include environment transitions, aggregation and replay recording.

| controller | us_per_call |
|---|---|
| DQN | 134.432 |
| Fixed setpoint | 0.412 |
| PPO | 227.113 |
| Q-Learning | 22.632 |
| Rule-based | 0.540 |
| Rule-based (no hysteresis) | 0.308 |
| SARSA | 21.041 |

[Run manifest and frozen rationale](artifacts/deadline/final_freeze.json) · [Final split audit](artifacts/deadline/final_integrity.json) · [Historical checkpoint IDs](artifacts/deadline/verified_history.csv) · [Development checkpoints](artifacts/deadline/development) · [Final checkpoints](artifacts/deadline/final).

The live dashboard was checked in headless Edge. [Development screenshot](artifacts/deadline/dashboard_development.png) · [Final screenshot](artifacts/deadline/dashboard_final.png) · [Regression tests](artifacts/deadline/final_tests.log) · [Ruff](artifacts/deadline/ruff.log) · [Whitespace check](artifacts/deadline/whitespace.log).

## Run and reproduce

From the balanced checkout, use PowerShell. Completed runs are verified and reused. Opening the dashboard starts no training. Under Compare, expand Verified controller comparison and select the partition.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python scripts/deadline_run.py smoke
python scripts/deadline_run.py development
python scripts/deadline_run.py final
python scripts/deadline_results.py
python -m pytest -q
python -m ruff check .
git diff --check
python -m streamlit run app.py
```
