# Phase 5 — Duration-V2 primary study

Longer training increased trusted state-action coverage and reduced probe fallback across all three surrogates. Mean validation power savings fluctuated with duration for both algorithms on every surrogate. Q-Learning at 1,000 episodes on the levels forest was the only configuration to meet the joint benchmark on average. It saved 1.005% with full service and zero observed violations, but only two of four folds reached 1% saving. The proposed selection rule therefore leaves the duration open.

The final resume check verified all 432 expected artifacts and found zero remaining jobs. [Final verification manifest](../../artifacts/duration_studies/2026-12-06-74d31d9f43594df583695cd2fcf04980/manifest.json)

## Design and integrity checks

The comparison uses independent Q-Learning and SARSA agents at 300, 500, 1,000, 2,000 and 5,000 episodes. Each fold has nine training scenarios and three validation scenarios, one at each development load. Both designated trace groups stay within their partition. The preflight compared 66 development pairs and found zero cross-partition target conflicts across the four folds. Each fold supplied 6,480 training and 2,160 validation rows. The four 100% scenarios remain reserved.

One surrogate per fold and variant serves multiple independent agents. Each surrogate uses 50 estimators or iterations and seed 42. The encoder bounds, terminal penalty, initial Q-values and probe states derive from the training partition. Agents use seeds 42, 43 and 44, learning rate 0.10, discount 0.90 and epsilon decreasing from 1.00 to 0.05 over the first 60% of the budget. The horizon is 50 steps, the safety limit is 29 °C and serious termination occurs strictly above 30.5 °C. Historical V1 results are excluded by membership and identity.

In the balanced checkout, all 75 tests passed in 36.05 seconds. Windows reported one logical-core fallback warning. Ruff and the Git whitespace check passed. There were 93.62 GiB free before training. The initial full dry run found four compatible pilot results and 428 remaining identities. [Preflight audit](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/integrity.json) · [Expected identities and effective configuration](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/manifest.json)

## Commands and execution groups

PowerShell used the balanced checkout's source path. Folds ran in parallel within each stage, in independent processes. The following commands show the calls for one fold. The same runner arguments applied for folds 2–4. Both resumed pilot rules and both 300-episode agents were from V2 fold 1, seed 42.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q
python -m ruff check .
git diff --check
python scripts/run_training_duration.py --help
python -u scripts/run_training_duration.py --folds Duration-V2-1 Duration-V2-2 Duration-V2-3 Duration-V2-4 --schedules proportional --resume --dry-run
$fold = 'Duration-V2-1'
python -u scripts/run_training_duration.py --variants levels --folds $fold --budgets 300 500 1000 --schedules proportional --resume --execute
python -u scripts/run_training_duration.py --variants levels --folds $fold --budgets 2000 5000 --schedules proportional --resume --execute
```

Stage A completed 72 RL settings and 24 rule evaluations. All 96 settings had nine matched starts and 100% completion. The artifacts occupy 108,865,557 bytes including reused pilot artifacts. Across four folds and three seeds, the levels forest at 1,000 episodes gave Q-Learning 1.005% mean saving and zero violating validation steps. Six of its 12 individual runs passed the benchmark. Averaging across runs can conceal below-threshold groups.

## Selection procedure

For each algorithm, surrogate and budget, first match each agent to the stateful baseline within its fold and seed. A run passes the numerical benchmark with at least 1% lower mean facility power and no increase in either episode violation rate or pooled violating-step rate. Count passes and failures across all 12 runs. Also compare training budgets with the same algorithm's matched 300-episode reference and compare both rule controllers on identical starts.

For a conservative candidate screen, average the paired results over the three seeds in each fold. Require each fold to retain baseline completion, avoid increases in both safety measures, and achieve at least 1% saving on both all starts and matched full-horizon pairs. Among qualifying durations for an algorithm and surrogate, prefer the shortest. Inspect worst scenarios and switching before making a final selection. If the screen is empty, report near misses and leave the final choice open. Fold and seed SDs are descriptive. Starts repeat across seeds and development training partitions overlap.

## Completed matrix

All 432 expected setting identities have distinct completed artifacts. The 360 learned policies cover every algorithm, surrogate, budget, fold and agent seed combination. The other 72 are matched rule controllers. Four compatible recovery-pilot settings were reused. The runner executed 428 additional settings. The 24 repeated reference rows in Stage B were verified by identity and counted once in the consolidated results. All stage execution records report zero failures. Each setting used nine matched starts. All 12 development scenarios contributed validation episodes.

Stage C called the existing runner once per fold and variant with the following arguments.

```powershell
foreach ($variant in @('deltas','monotone')) {
  python -u scripts/run_training_duration.py --variants $variant --folds $fold --budgets 300 500 1000 2000 5000 --schedules proportional --resume --execute
}
```

### Runtime and storage

| Variant | New settings | Active wall min¹ | Fit and prepare s² | Training worker min² | Evaluation worker s² | New artifact MiB |
|---|---|---|---|---|---|---|
| Monotone | 144 | 22.10 | 18.7 | 84.35 | 34.8 | 324.0 |
| RF deltas | 144 | 16.52 | 7.9 | 62.87 | 33.7 | 326.7 |
| RF levels | 140 | 21.26 | 18.3 | 81.14 | 36.1 | 321.0 |

¹ The combined active run windows span approximately 59.9 minutes. These are first-start to last-finish intervals per stage and variant. Interpreter startup, analysis and the pause between chats are excluded. ² Worker times sum parallel processes and can exceed wall time. Levels required two batches of four fits. The remaining variants required four fits each. Storage covers new experiment files and excludes the four reused pilot artifacts, manifests and reporting files. [Per-job timings and bytes](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/runtime.csv)

## Validation results

Each line gives equal weight to four folds and three seeds. Saving is relative to matched stateful hysteresis. The episode and step columns measure how often a violation occurred. Pooled step percentages use executed steps within each run, then average the 12 runs. Individual pass counts use all three numerical criteria. The last column applies the stricter fold-level screen including comparable service.

| Variant | Agent | Episodes | Mean kW | Saving % | Violating episodes % | Pooled steps % | Complete % | Pass / 12 | Qualifying folds / 4 |
|---|---|---|---|---|---|---|---|---|---|
| Monotone | Q-Learning | 300 | 1.9297 | 0.153 | 0.93 | 0.037 | 100.00 | 0 | 0 |
| Monotone | Q-Learning | 500 | 1.9296 | 0.157 | 0.93 | 0.037 | 100.00 | 0 | 0 |
| Monotone | Q-Learning | 1000 | 1.9289 | 0.193 | 0.00 | 0.000 | 100.00 | 0 | 0 |
| Monotone | Q-Learning | 2000 | 1.9297 | 0.153 | 0.00 | 0.000 | 100.00 | 0 | 0 |
| Monotone | Q-Learning | 5000 | 1.9294 | 0.170 | 0.00 | 0.000 | 100.00 | 0 | 0 |
| Monotone | SARSA | 300 | 1.9288 | 0.199 | 0.00 | 0.000 | 100.00 | 0 | 0 |
| Monotone | SARSA | 500 | 1.9298 | 0.150 | 0.00 | 0.000 | 100.00 | 0 | 0 |
| Monotone | SARSA | 1000 | 1.9299 | 0.141 | 0.00 | 0.000 | 100.00 | 0 | 0 |
| Monotone | SARSA | 2000 | 1.9284 | 0.222 | 0.00 | 0.000 | 100.00 | 0 | 0 |
| Monotone | SARSA | 5000 | 1.9285 | 0.213 | 0.00 | 0.000 | 100.00 | 0 | 0 |
| RF deltas | Q-Learning | 300 | 1.9349 | 0.426 | 15.74 | 3.923 | 97.22 | 3 | 1 |
| RF deltas | Q-Learning | 500 | 1.9330 | 0.522 | 16.67 | 3.082 | 95.37 | 3 | 1 |
| RF deltas | Q-Learning | 1000 | 1.9336 | 0.496 | 11.11 | 2.322 | 96.30 | 3 | 1 |
| RF deltas | Q-Learning | 2000 | 1.9357 | 0.383 | 16.67 | 1.759 | 100.00 | 3 | 1 |
| RF deltas | Q-Learning | 5000 | 1.9355 | 0.399 | 13.89 | 1.630 | 100.00 | 3 | 1 |
| RF deltas | SARSA | 300 | 1.9312 | 0.616 | 11.11 | 2.361 | 96.30 | 2 | 1 |
| RF deltas | SARSA | 500 | 1.9368 | 0.323 | 18.52 | 2.300 | 98.15 | 3 | 1 |
| RF deltas | SARSA | 1000 | 1.9323 | 0.563 | 14.81 | 1.868 | 98.15 | 2 | 1 |
| RF deltas | SARSA | 2000 | 1.9382 | 0.259 | 17.59 | 1.333 | 100.00 | 2 | 1 |
| RF deltas | SARSA | 5000 | 1.9382 | 0.260 | 11.11 | 0.907 | 100.00 | 3 | 1 |
| RF levels | Q-Learning | 300 | 1.9575 | 0.743 | 1.85 | 0.037 | 100.00 | 6 | 2 |
| RF levels | Q-Learning | 500 | 1.9569 | 0.764 | 0.93 | 0.037 | 100.00 | 4 | 1 |
| RF levels | Q-Learning | 1000 | 1.9523 | 1.005 | 0.00 | 0.000 | 100.00 | 6 | 2 |
| RF levels | Q-Learning | 2000 | 1.9602 | 0.598 | 0.93 | 0.019 | 100.00 | 5 | 1 |
| RF levels | Q-Learning | 5000 | 1.9591 | 0.657 | 0.93 | 0.019 | 100.00 | 5 | 2 |
| RF levels | SARSA | 300 | 1.9518 | 1.030 | 1.85 | 0.037 | 100.00 | 6 | 2 |
| RF levels | SARSA | 500 | 1.9542 | 0.901 | 0.93 | 0.037 | 100.00 | 6 | 2 |
| RF levels | SARSA | 1000 | 1.9566 | 0.790 | 0.93 | 0.019 | 100.00 | 6 | 2 |
| RF levels | SARSA | 2000 | 1.9595 | 0.635 | 3.70 | 0.074 | 100.00 | 6 | 2 |
| RF levels | SARSA | 5000 | 1.9534 | 0.946 | 1.85 | 0.037 | 100.00 | 5 | 2 |

Overall, 82 of 360 RL runs passed and 278 failed the numerical benchmark. There were 20 early thermal endings and 0 data-end truncations across 3240 RL evaluation episodes. Matched full-horizon comparisons totalled 3220. These are repeated paired evaluations. [Individual benchmark decisions](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/benchmark.csv)

### Rule comparisons and the 300-episode reference

| Variant | Controller | Power kW | Violating episodes % | Pooled steps % | Complete % | Switching % |
|---|---|---|---|---|---|---|
| Monotone | Rule-based | 1.9326 | 0.00 | 0.000 | 100.00 | 1.97 |
| Monotone | Rule-based (no hysteresis) | 1.9309 | 0.00 | 0.000 | 100.00 | 5.05 |
| RF deltas | Rule-based | 1.9432 | 4.63 | 0.093 | 100.00 | 3.57 |
| RF deltas | Rule-based (no hysteresis) | 1.9407 | 4.63 | 0.093 | 100.00 | 9.83 |
| RF levels | Rule-based | 1.9720 | 0.00 | 0.000 | 100.00 | 2.17 |
| RF levels | Rule-based (no hysteresis) | 1.9674 | 0.00 | 0.000 | 100.00 | 7.35 |

The next table compares independent 5,000- and 300-episode agents on the same folds, scenarios and seeds. Changes in saving and switching are percentage points.

| Variant | Agent | Change in saving | Change in episode violation rate | Change in switching | 5,000-episode matched-full saving % |
|---|---|---|---|---|---|
| Monotone | Q-Learning | +0.017 | -0.93 | +4.04 | 0.170 |
| RF deltas | Q-Learning | -0.027 | -1.85 | -1.18 | 0.399 |
| RF levels | Q-Learning | -0.086 | -0.93 | -3.29 | 0.657 |
| Monotone | SARSA | +0.014 | +0.00 | +12.00 | 0.213 |
| RF deltas | SARSA | -0.356 | -0.00 | +0.47 | 0.260 |
| RF levels | SARSA | -0.083 | +0.00 | +19.95 | 0.946 |

### Candidate and scenario checks

At the level of means across the 12 fold and seed runs, 1 of the 30 configurations satisfied the three numerical criteria. The fold-level service screen below checks whether that result persists across validation partitions.

No configuration met the proposed safety, power and comparable-service screen in all four development folds. No duration is selected. The following near misses are ordered by qualifying folds, safe comparable folds and mean matched-full saving.

| Variant | Agent | Budget | Qualifying folds | Safe comparable folds | Saving % | SD across fold means | SD across seed means |
|---|---|---|---|---|---|---|---|
| RF levels | Q-Learning | 1000 | 2 | 4 | 1.005 | 1.435 | 0.182 |
| RF levels | SARSA | 300 | 2 | 3 | 1.030 | 1.406 | 0.400 |
| RF levels | SARSA | 5000 | 2 | 3 | 0.946 | 1.433 | 0.358 |
| RF levels | SARSA | 500 | 2 | 3 | 0.901 | 1.539 | 0.028 |

Averaging both agents and all five budgets within each surrogate reveals the following scenario sensitivities. The detailed tables preserve each agent, budget and seed.

| Variant | Lowest mean saving scenario | Saving % | Highest pooled violation scenario | Pooled steps % |
|---|---|---|---|---|
| Monotone | WallTest_75percent | -0.851 | PlateWallTest_50percent | 0.089 |
| RF deltas | WallTest_75percent | -1.192 | PlateTest_75percent | 19.280 |
| RF levels | PlateTest_25percent | -2.112 | PlateTest_25percent | 0.378 |

## Training diagnostics

This table uses the mean reward per step over the final 100 training episodes, final trusted state-action coverage, and fallback on fixed training-only probes. The change column measures greedy decisions that differed between the final two probe checkpoints of the 5,000-episode agents.

| Variant | Agent | Final-window reward, 300 → 5,000 | Trusted pairs % | Fallback % | Greedy change % |
|---|---|---|---|---|---|
| Monotone | Q-Learning | -3.339 → -3.329 | 50.1 → 74.4 | 45.0 → 19.5 | 13.0 |
| Monotone | SARSA | -3.340 → -3.330 | 50.3 → 74.7 | 44.5 → 19.4 | 12.5 |
| RF deltas | Q-Learning | -3.540 → -3.342 | 63.9 → 93.4 | 30.1 → 6.1 | 15.0 |
| RF deltas | SARSA | -3.444 → -3.349 | 63.9 → 93.3 | 29.9 → 6.0 | 16.4 |
| RF levels | Q-Learning | -3.330 → -3.331 | 60.9 → 89.3 | 33.1 → 8.2 | 13.5 |
| RF levels | SARSA | -3.329 → -3.329 | 61.3 → 89.0 | 32.9 → 8.5 | 15.3 |

Training histories contain discounted return, episode total reward, cumulative reward, average reward per executed step, violations and switching. Moving averages are computed independently inside each run before aggregation. Endpoints or flat intervals alone cannot establish mathematical convergence. Proportional decay also extends exploration as training duration grows, so the experiment cannot isolate a pure effect of additional updates.

Across the six algorithm–surrogate combinations, 0 showed nondecreasing mean validation savings at every budget. Extending 2,000 episodes to 5,000 changed mean saving by -0.010 to +0.312 percentage points. These paired budget results assess the practical value of further training. A common plateau would require a prespecified tolerance and more independent validation evidence.

## Outputs and next decision

[All runs and paired differences](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/all_runs.csv) · [All metrics and variability](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/configuration_comparison.csv) · [Fold means](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/fold_comparison.csv) · [Seed means](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/seed_comparison.csv) · [Scenario-level paired results](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/all_scenarios.csv) · [Training endpoints](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/convergence_by_run.csv) · [Probe checkpoints](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/training_probes.csv) · [Numerical training curves](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/training_curves.csv)

[Training coverage](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/training_coverage.png) · [Training moving averages](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/training_moving_averages.png) · [Training probes](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/training_probes.png) · [Training reward](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/training_reward.png) · [Training runtime](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/training_runtime.png) · [Validation power](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/validation_power.png) · [Validation savings](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/validation_savings.png) · [Validation switching](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/validation_switching.png) · [Validation tradeoff](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/validation_tradeoff.png) · [Validation violation episodes](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/validation_violation_episodes.png) · [Validation violation steps](../../artifacts/duration_studies/2026-12-06-28b0f341b85948c69809b40c72079f6f/figures/validation_violation_steps.png)

All power results describe surrogate simulations using observational AAU data. The limited number of matched starts, shared trajectories inside grouped folds and overlapping training partitions limit inference. Review the fold-level and worst-scenario evidence before locking a duration. A separately approved fixed-decay comparison could distinguish additional training from longer exploration. At 300 episodes the two schedules coincide. The final 100% evaluation requires a locked selection and separate approval.

An orchestration issue occurred after the delta-model jobs finished. The wrapper initially tried to decode Windows console text as UTF-8. Reading only the manifest information from those logs recovered the existing jobs. All 144 delta settings passed the subsequent verification. No agent was retrained for this issue.
