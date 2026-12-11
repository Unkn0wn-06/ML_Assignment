# Training duration study — Phase 3 technical progress

The duration profile now collects one history row per executed training episode and a separate greedy-policy diagnostic at selected checkpoints. Q-Learning and SARSA use their existing action selection, update equations and environment. Verification used synthetic scenarios. No duration sweep or AAU training was performed.

## Changes and integration

| File | Purpose |
|---|---|
| [Study configuration](../../configs/training_duration.json) | Enables monitoring in duration runs. Sets checkpoint interval 50, trailing windows 50 and 100, and expected timestep two minutes. |
| [Tabular trainer](../../src/data_centre_rl/training.py) | Optionally passes the executed transition and its updated visit count to the monitor. Keeps the existing callback and learning-curve columns. |
| [Training history](../../src/data_centre_rl/training_history.py) | Computes episode statistics, incremental coverage, trailing averages and fixed-state greedy probes. |
| [Duration adapter](../../src/data_centre_rl/duration_study.py) and [experiment store](../../src/data_centre_rl/experiment_store.py) | Pass and save effective monitoring options, history schema, probe records, final coverage and runtime. |
| [History tests](../../tests/test_training_history.py) and [duration integration tests](../../tests/test_duration_study.py) | Check numerical definitions, policy isolation, schedule checkpoints, historical tables and round-trip CSV values for both algorithms. |
| [Timing script](../../scripts/benchmark_training_history.py) | Reproduces the matched synthetic timing comparison and prints example history rows. |

Integration points also inspected include the environment’s step information, the tabular agent’s greedy decision method, the experiment orchestrator, dashboard learning chart, standalone training script and balanced runner. Existing callers that omit monitoring keep their existing two-column training curve. The duration profile opts in by default. Set its `monitoring` value to `null` for a matched unmonitored run, `probe_interval` to zero to skip probes, or `moving_windows` to an empty list to keep just raw columns.

## Episode history schema 1

One row describes a training episode for one algorithm and seed. All means use executed steps. Below, percentages use 0–100 and fractions or shares use 0–1.

| Columns | Definition |
|---|---|
| `step`, `episode`, `algorithm`, `seed`, `epsilon` | One-based episode number in both index columns, algorithm name, training seed and exploration probability used for this episode. |
| `steps`, `cumulative_steps` | Executed environment steps in this episode and since training started, respectively. |
| `episode_total_reward`, `average_reward_per_step`, `reward`, `discounted_return` | Undiscounted sum within the episode, sum divided by steps, legacy alias for that average, and sum of rewards weighted by γ raised to the zero-based step index. |
| `total_energy_penalty`, `total_pue_penalty`, `total_temperature_penalty`, `total_switching_penalty`, `total_termination_penalty` | Sums of the environment’s positive cost components. Their negative sum gives total episode reward. The energy penalty is a reward cost, with no kWh interpretation. |
| `mean_p_dc_kw`, `mean_pue`, optional `estimated_energy_kwh` | Mean modelled facility power and PUE. Energy uses mean kW × executed steps × timestep minutes / 60. The AAU profile specifies the previously verified two-minute cadence. The estimator checks within-scenario training timestamps against that cadence; absent or inconsistent timing omits the energy column. |
| `mean_outlet_c`, `min_outlet_c`, `max_outlet_c`; corresponding `mean_supply_c`, `min_supply_c`, `max_supply_c` | Post-action outlet readings and applied, bounded supply temperatures in °C. |
| `violating_steps`, `violating_step_pct`, `any_violation`, `serious_steps` | Count with positive outlet excess, 100 × that count / steps, whether the count is positive, and count flagged as serious by the environment. |
| `early_termination`, `end_reason`, `completed_horizon` | Whether thermal termination occurred before the horizon, the reason (`violation`, `horizon` or `data_end`), and whether the horizon’s step count was reached. A violation on the final step retains both facts. |
| `switches`, `switching_rate`, `action_0_share`, `action_1_share`, `action_2_share` | Changes between consecutive executed actions, changes / (steps − 1), and each action’s count / steps. A one-step episode has switching rate zero. The environment’s switching penalty also considers its reset action; that cost is logged separately. |
| `visited_states`, `visited_pairs`, `trusted_pairs` | Cumulative counts after learning updates. A state or pair counts on its first update. A pair becomes trusted on its tenth visit under the study settings. |
| `state_coverage_pct`, `pair_coverage_pct`, `trusted_pair_coverage_pct` | Cumulative counts divided by the encoder’s theoretical capacities. For SafetyStateEncoder these are 162 states and 486 pairs. Some combinations may be physically unreachable. |
| `new_states`, `new_pairs` | Increases in cumulative counts during this episode. |
| `episode_seconds`, `cumulative_training_seconds` | Wall time from episode start to completion of its summaries and any probe, and elapsed time since monitor setup finished. The separately stored controller training time includes setup and postprocessing. |

A zero-step episode cannot produce meaningful averages and is rejected before division. The training exploration policy does not use the greedy visit-threshold fallback. Fallback frequency therefore belongs in the policy probe.

## Policy probes and trailing windows

The probe uses only the current context’s training partition. Within each scenario it sorts by time and uses adjacent outlet measurements for the trend input. For the first row it uses the reset action, maintain. For subsequent rows it enumerates the three possible previous actions because AAU did not log commands. These are hypothetical action contexts. Duplicate encoded states are removed and the remaining states are sorted. Comparable runs see the same states regardless of agent seed.

At each interval and the final episode, a separate reader invokes the agent’s existing greedy decision method with exploration disabled. The learner’s previous observation, last action, decision explanation, fallback flag, exploration rate, RNG, Q-table and visit counts are preserved. Each distinct probe state carries equal weight. The output reports `probe_states`, `trusted_states` (at least one eligible action), `fallback_count`, `fallback_pct` and `action_changed_pct` relative to the previous checkpoint. The first change percentage is missing because it has no predecessor. A stable fallback policy can still have poor thermal outcomes.

After training, the monitor adds suffixes such as `_ma50` and `_ma100` to episode total reward, average reward per step, mean facility power, any-violation indicator, violating-step percentage, switching rate and trusted-pair coverage percentage. Windows are trailing, within one run and require a full window. The smoothed binary indicator is the fraction of episodes with violations. The mean of episode violating-step percentages weights episodes equally; a pooled step rate instead uses summed counts divided by summed steps.

## Storage and compatibility

The existing experiment folder contains `learning__<run>.csv`, optional `probe__<run>.csv` and `timings__<run>.csv`. The metadata settings capture effective monitoring options, history schema version 1, final coverage counts, cumulative steps and training seconds. The unique experiment ID and partition fingerprints continue to identify the run. Records are accumulated in memory and written through the existing atomic table writer. There are no per-step disk writes. Pair coverage increments on threshold crossings, so monitoring does not scan the Q-table at every step.

Old saved learning tables remain readable with just `step` and `reward`. Existing charts can continue to use those columns. Historical experiment archives do not acquire retrospective probe, energy or coverage estimates.

## Synthetic example and timing

Both algorithms used seed 42, 20 training episodes, horizon 20 and the same fitted eight-tree surrogate on synthetic observations. The table shows the final training episode of each algorithm. These values verify the logging path and have no interpretation as AAU performance results.

| Algorithm | Steps | Total reward | Reward/step | Discounted return | Mean kW | Violating steps | Switching rate | Visited / trusted pairs to date |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q-Learning | 20 | −61.984206 | −3.099210 | −27.169219 | 2.042807 | 0% | 68.42% | 46 / 21 |
| SARSA | 20 | −62.112719 | −3.105636 | −27.276361 | 2.047091 | 0% | 73.68% | 43 / 20 |

The benchmark alternates execution order, discards the first pair and compares medians of five matched pairs per algorithm. It measures trainer wall time including monitor construction and postprocessing, excluding model fitting, environment construction and disk writes. Probes ran every five episodes to exercise multiple checkpoints. Q-Learning took **0.04177 s off / 0.05411 s on (+29.5%)**. SARSA took **0.04253 s off / 0.05400 s on (+27.0%)**. Short runs magnify setup costs. These timings cannot establish overhead at 5,000 episodes; the duration profile probes every 50.

## Verification and next phase

The suite checks monitored versus unmonitored Q-values, visit arrays, RNG state and legacy reward series for both learners. Other checks cover first/final checkpoints, known greedy-action changes, fallback, moving averages, one-step and early endings, energy eligibility and saved CSV records. The existing dashboard tests run alongside these checks.

**Actual checks:** 70 tests passed in 25.89 seconds, including all 62 previous tests. The sole warning was the existing Windows CPU-detection fallback. Ruff and the Git whitespace check passed.

From PowerShell in the balanced worktree:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$env:COOLING_RL_LIBRARY = Join-Path $env:TEMP ("duration-monitor-tests-" + [guid]::NewGuid())
python -m pytest -q
python -m ruff check .
git diff --check
python scripts/benchmark_training_history.py
```

**Proposed Phase 4, pending approval:** orchestrate independent duration settings, reuse a fitted surrogate per compatible fold and variant, resume completed runs by effective configuration, and estimate remaining time from measured progress. Agree on the run list before launching longer experiments.
