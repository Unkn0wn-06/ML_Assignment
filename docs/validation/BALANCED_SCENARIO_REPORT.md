# Mixed balanced scenario evaluation

## Scope

Verified 16 files × 720 observations = 11,520 rows, uniformly two minutes apart within each scenario. Each experiment trains on 8,640 rows and tests on 2,880. No adjacent rows from one scenario cross the outer split.

## Scenario allocations

Cells give test loads. Each remaining cell in that configuration goes to training. Across all 24 experiments each scenario appears in testing six times and training eighteen times. The four numbered folds test each scenario once.

| ID | Initial fold | Baseline | Plate | Wall | PlateWall |
| --- | --- | --- | --- | --- | --- |
| MB-01 | 1 | 25% | 50% | 75% | 100% |
| MB-02 | — | 25% | 50% | 100% | 75% |
| MB-03 | — | 25% | 75% | 50% | 100% |
| MB-04 | — | 25% | 75% | 100% | 50% |
| MB-05 | — | 25% | 100% | 50% | 75% |
| MB-06 | — | 25% | 100% | 75% | 50% |
| MB-07 | — | 50% | 25% | 75% | 100% |
| MB-08 | — | 50% | 25% | 100% | 75% |
| MB-09 | — | 50% | 75% | 25% | 100% |
| MB-10 | 2 | 50% | 75% | 100% | 25% |
| MB-11 | — | 50% | 100% | 25% | 75% |
| MB-12 | — | 50% | 100% | 75% | 25% |
| MB-13 | — | 75% | 25% | 50% | 100% |
| MB-14 | — | 75% | 25% | 100% | 50% |
| MB-15 | — | 75% | 50% | 25% | 100% |
| MB-16 | — | 75% | 50% | 100% | 25% |
| MB-17 | 3 | 75% | 100% | 25% | 50% |
| MB-18 | — | 75% | 100% | 50% | 25% |
| MB-19 | 4 | 100% | 25% | 50% | 75% |
| MB-20 | — | 100% | 25% | 75% | 50% |
| MB-21 | — | 100% | 50% | 25% | 75% |
| MB-22 | — | 100% | 50% | 75% | 25% |
| MB-23 | — | 100% | 75% | 25% | 50% |
| MB-24 | — | 100% | 75% | 50% | 25% |

## Preliminary results

Reference model: Random forest (levels). Seeds: [42, 43]. All four agents trained independently per split and seed. The pilot budget was 36 episodes or 1792 deep-agent steps. Three matched evaluation starts per scenario, 50-step horizon and 29 °C limit. Earlier AAU experiments influenced the design; these are internal generalisation results.

Power and safety average scenarios equally. Any violation is percent of episodes; violating-step share pools steps within each scenario and seed before averaging. Seed SD is descriptive sample standard deviation. Paired kW uses equal-duration full-horizon episodes. Positive savings favour the candidate. The joint benchmark requires ≥1% lower scenario-balanced mean power and no increase in either safety measure.

| controller | mean_p_dc | power_saving_percent | any_violation | violating_step_share | paired_kw | benchmark_met | power_seed_sd | episodes_seed_sd_pp | steps_seed_sd_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DQN | 2.036 | -0.1694 | 16.6667 | 4.7292 | -0.0034 | False | 0.0136 | 5.8926 | 4.6846 |
| Fixed setpoint | 2.0386 | -0.2998 | 14.5833 | 4.4167 | -0.0061 | False | 0.007 | 2.9463 | 0.7071 |
| PPO | 2.0223 | 0.5024 | 10.4167 | 1.0 | 0.0102 | False | 0.008 | 2.9463 | 0.5893 |
| Q-Learning | 2.0383 | -0.2814 | 13.5417 | 4.3125 | -0.0057 | False | 0.007 | 4.4194 | 1.4437 |
| Rule-based | 2.0325 | 0.0 | 8.3333 | 0.6458 | 0.0 | False | 0.0049 | 0.0 | 0.0884 |
| SARSA | 2.0373 | -0.2359 | 14.5833 | 4.1042 | -0.0048 | False | 0.0027 | 2.9463 | 0.0295 |

Controllers meeting the joint benchmark: none.

## Results by fold

Safety columns are percentages.

| experiment | controller | mean_p_dc | any_violation | violating_step_share |
| --- | --- | --- | --- | --- |
| MB-01 | DQN | 2.0382 | 12.5 | 1.5 |
| MB-01 | Fixed setpoint | 2.0461 | 8.3333 | 2.25 |
| MB-01 | PPO | 2.0313 | 8.3333 | 0.4167 |
| MB-01 | Q-Learning | 2.0471 | 8.3333 | 2.25 |
| MB-01 | Rule-based | 2.0386 | 8.3333 | 0.4167 |
| MB-01 | SARSA | 2.0467 | 8.3333 | 1.9167 |
| MB-10 | DQN | 2.0424 | 20.8333 | 14.75 |
| MB-10 | Fixed setpoint | 2.039 | 16.6667 | 8.5 |
| MB-10 | PPO | 1.9973 | 8.3333 | 1.6667 |
| MB-10 | Q-Learning | 2.0385 | 16.6667 | 9.3333 |
| MB-10 | Rule-based | 2.0068 | 8.3333 | 1.6667 |
| MB-10 | SARSA | 2.0315 | 12.5 | 8.4167 |
| MB-17 | DQN | 2.0471 | 33.3333 | 2.6667 |
| MB-17 | Fixed setpoint | 2.0489 | 33.3333 | 6.9167 |
| MB-17 | PPO | 2.0423 | 25.0 | 1.9167 |
| MB-17 | Q-Learning | 2.0485 | 29.1667 | 5.6667 |
| MB-17 | Rule-based | 2.0621 | 16.6667 | 0.5 |
| MB-17 | SARSA | 2.0504 | 37.5 | 6.0833 |
| MB-19 | DQN | 2.0162 | 0.0 | 0.0 |
| MB-19 | Fixed setpoint | 2.0204 | 0.0 | 0.0 |
| MB-19 | PPO | 2.0184 | 0.0 | 0.0 |
| MB-19 | Q-Learning | 2.0189 | 0.0 | 0.0 |
| MB-19 | Rule-based | 2.0227 | 0.0 | 0.0 |
| MB-19 | SARSA | 2.0207 | 0.0 | 0.0 |

## Training exposure

Minimum and maximum over training scenarios, folds and seeds. Episode counts can differ by one for incomplete shuffled cycles; step counts also reflect episode length. Infeasible scenarios and actual starts are identified in exposure.csv (eligible start counts) and timings.csv (missing test scenarios).

| controller | min_episodes | max_episodes | min_steps | max_steps |
| --- | --- | --- | --- | --- |
| DQN | 3 | 3 | 142 | 150 |
| PPO | 3 | 3 | 142 | 150 |
| Q-Learning | 3 | 3 | 150 | 150 |
| SARSA | 3 | 3 | 150 | 150 |

Training scenario records with zero eligible starts: 0. Missing evaluation scenario entries: 0. Matched full-horizon episode pairs per controller: {'DQN': 96, 'Fixed setpoint': 96, 'PPO': 96, 'Q-Learning': 96, 'Rule-based': 96, 'SARSA': 96}.

## Computational estimate

| Algorithm | Pilot runs | Interactions/run | Training s/run | Full interactions/run | Projected hours (120 runs) |
| --- | --- | --- | --- | --- | --- |
| Q-Learning | 8 | 1800.0 | 0.2982 | 15000 | 0.0905 |
| SARSA | 8 | 1800.0 | 0.2936 | 15000 | 0.0892 |
| DQN | 8 | 1792.0 | 1.539 | 15104 | 0.4448 |
| PPO | 8 | 1792.0 | 1.8402 | 15104 | 0.5332 |

Measured pilot outputs: 5.1 MB. Projected serial total for one reference surrogate: approximately **1.18 hours** and **600 MB** of local outputs. This is a budget projection from this CPU run including model fitting and evaluation, not a full-scale timing. Deep-network warm-up, simulator speed, hardware and early stopping can change it. Three surrogates would require 1,440 agent runs; benchmark the other two before scheduling them.

## Interpretation

The 24 splits reuse the same 16 underlying scenarios; seeds repeat scenarios and initial conditions. The effective evidence is not 480 independent datasets. Descriptive summaries include mean, standard deviation, median and both extremes. Compare controllers within matched scenario, seed and start. Report durations and equivalent-service paired power alongside energy. Training-curve first/last quarters are descriptive and do not prove convergence.

The transition model uses supply as a proxy for unlogged actions. See [Cooling action validation](COOLING_ACTION_REPORT.md) for delayed responses, power sign reversals and forecast error. A numerical power saving in this simulator is not a verified facility energy saving.

## Progress checklist

- [x] Verify inventory, all 24 allocations and disjoint four-fold coverage.
- [x] Select simulator size on a chronological inner split; validate three simulators across four outer folds.
- [x] Run a small four-algorithm integration and a two-seed four-fold pilot with both baseline controllers.
- [x] Export matched outcomes, training durations, exposure, learning histories and grouped statistics.
- [ ] Obtain approval for the 24-combination, five-seed experiment.
- [ ] Perform external validation as a separate project.
