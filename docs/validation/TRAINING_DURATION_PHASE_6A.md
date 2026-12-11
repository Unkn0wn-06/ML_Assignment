# Phase 6A — Fixed exploration control

## Outcome

The four-fold AAU comparison verified 96 newly trained fixed-decay agents and 144 saved controls. Fixed decay met the numerical benchmark in 44 of 96 runs. At matched budgets, it improved mean simulated power saving in 3 of eight algorithm–budget comparisons. The best fixed candidate under the fold screen was SARSA at 1,000 episodes, with 0.965% mean saving, 100.00% completion and 2/4 qualifying folds.

No configuration qualified across all four folds. The final model remains open.

The final resume check found 240 compatible artifacts, zero remaining fits and zero pending settings. [Final verification manifest](../../artifacts/duration_studies/2026-12-06-17d200f54b534061a7d93ec6090f93e1/manifest.json)

## Configuration and checks

The RF levels surrogate used 50 trees, seed 42 and one fit per fold. Both tabular algorithms used independent initialisation, seeds 42–44, a 50-step horizon, learning rate 0.10, discount 0.90 and epsilon from 1.00 to 0.05. Fixed decay reaches the floor at episode 180 for every budget. Proportional decay reaches it at episodes 300, 600, 1,200 and 3,000 for the four comparison budgets. Both schedules reach it at 180 for the shared 300-episode reference.

The V2 integrity preflight checked 66 development pairs and found zero cross-partition conflicts. Each fold used nine training and three validation scenarios (6,480 and 2,160 rows). The two designated groups stayed together. Surrogate fitting and preprocessing, quantile supply bounds, initial values, terminal penalty and probe selection use each fold’s training data. Reward, action mapping, visit threshold, 29 °C limit and serious termination strictly above 30.5 °C were preserved. The 100% scenarios stayed reserved.

The tests passed all 75 cases in 44.68 seconds, with one Windows CPU-count warning. Ruff and the Git whitespace check passed. Before execution, 93.01 GiB was free. The dry run estimated 85.9 serial minutes and 436,474,794 bytes. It verified 120 proportional agents (including 24 equivalent 300-episode references) and 24 rule evaluations from Phase 5. Their artifact IDs matched the Phase 5 results.

Four parallel fold jobs executed 24 settings each with 0 recorded failures. Measured wall time including process startup and summary export was 16.47 minutes. The new artifacts used 287.5 MiB. Training accumulated 62.53 worker minutes, evaluation 23.2 worker seconds and fold preparation 7.9 worker seconds. Historical control timings were collected in earlier invocations and remain sensitive to concurrent machine load.

Post-run checks verified unique identities, per-episode epsilon against the expected schedule, partition fingerprints, and the exact nine scenario/seed/episode/start-row/horizon tuples across each matched group. The scenario comparison contains 288 fixed–proportional pairs; the run comparison contains 96.

[Initial manifest](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/manifest.json) · [Partition audit](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/integrity.json) · [Execution manifest directories](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/execution_jobs.json) · [Measured training and evaluation time](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/new_run_timing.csv)

## Validation against the rules

Power saving is calculated from episode-mean facility kW on matched starts. Thermal incidence is the fraction of episodes with any violating step. The pooled step rate divides total violating steps by executed steps within a run. Reported configuration means weight each of 12 fold/seed runs equally. The full-horizon comparison uses only starts where both agent and hysteresis controller provided all 50 steps.

| Rule | Mean kW | Violating episodes % | Pooled steps % | Completion % | Switching % |
|---|---|---|---|---|---|
| Rule-based | 1.972 | 0.000 | 0.000 | 100.000 | 2.173 |
| Rule-based (no hysteresis) | 1.967 | 0.000 | 0.000 | 100.000 | 7.351 |

| Agent | Episodes | Schedule | kW | Saving vs hysteresis % | Saving vs stateless % | Violating episodes % | Pooled steps % | Completion % | Full saving % | Pass / 12 | Folds / 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q-Learning | 300 | shared | 1.958 | 0.743 | 0.510 | 1.852 | 0.037 | 100.000 | 0.743 | 6 | 2 |
| Q-Learning | 500 | fixed | 1.958 | 0.706 | 0.473 | 0.926 | 0.019 | 100.000 | 0.706 | 5 | 2 |
| Q-Learning | 500 | proportional | 1.957 | 0.764 | 0.531 | 0.926 | 0.037 | 100.000 | 0.764 | 4 | 1 |
| Q-Learning | 1000 | fixed | 1.961 | 0.572 | 0.339 | 2.778 | 0.074 | 100.000 | 0.572 | 6 | 2 |
| Q-Learning | 1000 | proportional | 1.952 | 1.005 | 0.773 | 0.000 | 0.000 | 100.000 | 1.005 | 6 | 2 |
| Q-Learning | 2000 | fixed | 1.955 | 0.867 | 0.635 | 1.852 | 0.037 | 100.000 | 0.867 | 6 | 2 |
| Q-Learning | 2000 | proportional | 1.960 | 0.598 | 0.365 | 0.926 | 0.019 | 100.000 | 0.598 | 5 | 1 |
| Q-Learning | 5000 | fixed | 1.960 | 0.627 | 0.393 | 0.926 | 0.019 | 100.000 | 0.627 | 4 | 2 |
| Q-Learning | 5000 | proportional | 1.959 | 0.657 | 0.424 | 0.926 | 0.019 | 100.000 | 0.657 | 5 | 2 |
| SARSA | 300 | shared | 1.952 | 1.030 | 0.798 | 1.852 | 0.037 | 100.000 | 1.030 | 6 | 2 |
| SARSA | 500 | fixed | 1.956 | 0.815 | 0.582 | 1.852 | 0.093 | 100.000 | 0.815 | 5 | 2 |
| SARSA | 500 | proportional | 1.954 | 0.901 | 0.669 | 0.926 | 0.037 | 100.000 | 0.901 | 6 | 2 |
| SARSA | 1000 | fixed | 1.953 | 0.965 | 0.733 | 0.926 | 0.019 | 100.000 | 0.965 | 6 | 2 |
| SARSA | 1000 | proportional | 1.957 | 0.790 | 0.557 | 0.926 | 0.019 | 100.000 | 0.790 | 6 | 2 |
| SARSA | 2000 | fixed | 1.958 | 0.717 | 0.484 | 1.852 | 0.056 | 100.000 | 0.717 | 6 | 2 |
| SARSA | 2000 | proportional | 1.960 | 0.635 | 0.402 | 3.704 | 0.074 | 100.000 | 0.635 | 6 | 2 |
| SARSA | 5000 | fixed | 1.958 | 0.703 | 0.470 | 1.852 | 0.037 | 100.000 | 0.703 | 6 | 2 |
| SARSA | 5000 | proportional | 1.953 | 0.946 | 0.714 | 1.852 | 0.037 | 100.000 | 0.946 | 5 | 2 |

Across 864 fixed-policy evaluation episodes there were 0 early thermal exits and 0 data-end truncations. 864 comparisons provided full service for both controllers.

## Matched schedule differences

Each difference is fixed minus proportional for the same algorithm, budget, fold and seed. Savings, switching and coverage differences are percentage points. Reward is validation reward per executed step. The two SD columns describe variation in the savings difference across four seed-averaged folds and three fold-averaged seeds.

| Agent | Episodes | Saving Δ | Fold SD | Seed SD | Switching Δ | Reward Δ | Visited Δ | Trusted Δ | Probe fallback Δ | Training seconds Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| Q-Learning | 500 | -0.058 | 0.273 | 0.097 | -1.190 | -0.002 | 0.343 | -0.463 | 0.441 | 0.649 |
| Q-Learning | 1000 | -0.432 | 0.440 | 0.104 | -3.836 | 0.001 | 0.171 | -0.086 | 0.175 | 2.267 |
| Q-Learning | 2000 | 0.269 | 0.307 | 0.395 | 7.407 | -0.002 | -0.017 | 0.051 | -0.051 | -9.418 |
| Q-Learning | 5000 | -0.030 | 0.282 | 0.453 | 12.736 | -0.006 | 0.086 | -0.532 | 0.392 | -28.843 |
| SARSA | 500 | -0.086 | 0.146 | 0.193 | 9.694 | -0.003 | -0.017 | 0.737 | -0.664 | 0.811 |
| SARSA | 1000 | 0.175 | 0.349 | 0.213 | -6.311 | 0.006 | -0.257 | 0.360 | -0.973 | 1.936 |
| SARSA | 2000 | 0.082 | 0.454 | 0.233 | 12.680 | -0.008 | 0.223 | 0.137 | -0.157 | -17.808 |
| SARSA | 5000 | -0.244 | 0.541 | 0.426 | -14.059 | -0.000 | 0.171 | 0.137 | -0.115 | -32.438 |

## Benchmark and fold-level evidence

A run passes with at least 1% saving against stateful hysteresis and no increase in either safety rate. For the fold screen, first average paired results across the three seeds within a fold. Require both safety conditions, completion at least equal to hysteresis, and at least 1% saving on all starts and full-horizon pairs. All four folds must pass. Ranking near misses by qualifying folds, then safe comparable folds, then matched-full saving does not alter those thresholds.

For fixed decay, 52 of 96 runs missed the numerical benchmark. 0 of eight configurations satisfied it on average. For the best fixed candidate, the fold results were:

| Fold | Saving % | Full saving % | Episode violations Δ pp | Pooled steps Δ pp | Completion Δ pp | Pass |
|---|---|---|---|---|---|---|
| Duration-V2-1 | 2.260 | 2.260 | 0.000 | 0.000 | 0.000 | True |
| Duration-V2-2 | 0.308 | 0.308 | 0.000 | 0.000 | 0.000 | False |
| Duration-V2-3 | 1.812 | 1.812 | 0.000 | 0.000 | 0.000 | True |
| Duration-V2-4 | -0.520 | -0.520 | 3.704 | 0.074 | 0.000 | False |

Scenario detail for that candidate, showing the lowest and highest seed-averaged savings:

| Scenario | Saving % | Completion % | Pooled steps % |
|---|---|---|---|
| PlateTest_25percent | -1.349 | 100.000 | 0.222 |
| PlateWallTest_50percent | -0.699 | 100.000 | 0.000 |
| PlateWallTest_75percent | 3.025 | 100.000 | 0.000 |
| PlateTest_75percent | 3.963 | 100.000 | 0.000 |

## Outputs

[Configuration means, coverage, reward and benchmark](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/configuration_summary.csv) · [All 240 settings](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/all_runs.csv) · [All 720 scenario rows](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/all_scenarios.csv) · [Paired fold/seed runs](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/paired_runs.csv) · [Paired scenarios](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/paired_scenarios.csv) · [Paired fold means](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/paired_fold_means.csv) · [Paired seed means](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/paired_seed_means.csv) · [Matched differences and variability](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/paired_summary.csv) · [Fold qualification](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/fold_means.csv)

[Validation plots](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/validation.png) · [Coverage, fallback and decisions](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/training.png) · [Power saving differences by fold](../../artifacts/duration_studies/2026-12-06-ebc6436c72414b40b96c231202eab120/paired_folds.png)

## Reproduction in Windows PowerShell

From the balanced checkout, verify the source path and run the checks and dry run. The execution helper invoked the runner once per fold in parallel. The loop below gives the same arguments sequentially.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q
python -m ruff check .
git diff --check
python scripts/run_training_duration.py --help
$studyArgs = @('--variants','levels','--budgets','300','500','1000','2000','5000','--schedules','fixed','proportional','--resume')
python scripts/run_training_duration.py @studyArgs --dry-run
foreach ($i in 1..4) {
  python -u scripts/run_training_duration.py @studyArgs --folds "Duration-V2-$i" --execute
}
```

## Phase 6B proposal for separate approval

Keep proportional decay as the reference for the next one-factor comparison. At 1,000 episodes, fixing decay reduced Q-Learning’s mean saving from 1.005% to 0.572% and raised its episode violation rate from zero to 2.778%. SARSA improved under fixed decay at the same budget, but used 0.520% more power than hysteresis in fold 4 and also increased its violation rate there. Fold 4 and PlateTest at 25% load warrant particular attention when comparing the next candidates.

Use RF levels at the 1,000-episode proportional reference as the initial control. It already passed the Phase 5 benchmark on average with full service, zero observed violations and incomplete fold qualification. Start with one learning-rate change from 0.10 to 0.05 for both Q-Learning and SARSA. Four folds × three seeds × two agents gives 24 new RL runs; reuse 24 matched RL controls and the two rules for each fold/seed. Keep the Phase 5 monotone summaries available as a surrogate-sensitivity comparison. Inspect failed folds and apply the same service and safety screen before considering savings. A further 0.20 arm would add 24 runs only after reviewing the first comparison.

If justified later, test one discount change from 0.90 to 0.95 before considering 0.99. Each alternative costs 24 runs on this same design. Reserve reward changes for a separate stage. The candidate switching penalties are 0.05, 0.10 and 0.20; temperature penalties are 10, 15 and 20. Each single changed weight would add 24 agents plus refreshed reference evaluations for comparable reward accounting. Changing a temperature weight changes the training-derived initial Q-value whenever measured training rows exceed the limit. The current initialization omits switching cost; the current terminal coefficient uses only training maxima for energy and PUE. Temperature or switching weight changes can therefore shift the relative cost of continuation versus early exit even when the terminal coefficient is unchanged. Recompute effective settings and regression-test discounted safe continuation, violations and early termination for each proposed reward or gamma change before training. Reuse only compatible identities.

These are simulated responses to observational AAU trajectories. Repeated starts, overlapping training sets and repeated development-fold tuning limit independent evidence. Smoother reward or higher coverage cannot establish mathematical convergence. The shared 300-episode result is one control. Final selection and held-out evaluation remain separate decisions.
