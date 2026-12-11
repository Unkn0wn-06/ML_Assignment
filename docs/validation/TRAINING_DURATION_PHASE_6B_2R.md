# Phase 6B.2R — development-only surrogate response investigation

## Finding

On fold 4 Plate25, the RF levels fit predicts a mean **+0.00307 kW** change for a 0.5 °C warmer command on 520 of 719 observations. The other two fits also give positive averages, with different magnitudes. The measured within-Plate25 supply/power correlation is -0.041. The estimated command effect is small relative to held-out power prediction error. Level error does not directly bound error in paired differences. A physical actuator response remains unidentified.

## Data boundary and verification

Balanced checkout, branch `feature/mixed-balanced-scenario-training`. Only twelve allowlisted 25%, 50%, and 75% measurement files were opened. Each has 720 observations spaced two time-index units apart. The README and PROJECT_GUIDANCE describe facility and IT power in kW, supply/return and inlet/outlet as averaged temperatures in °C, and PUE as a ratio. Baseline, Plate, PlateWall and Wall denote configurations. Nominal load labels differ from measured IT demand. The inspected project materials provide no independent actuator telemetry, randomized commands, sensor calibration or synchronization record.

The V2 integrity audit matched the historical audit, including grouped related scenarios. Each fold used nine training and three validation scenarios. All 12 train-only refits reproduced the archived configuration (seed 42, 50 trees or iterations), source digest, software versions, supply bounds and partition fingerprints. Seeded rule-based rollouts matched the checksummed historical replays for starting rows, commands' resulting supply, PUE, power, temperatures, exogenous inputs and episode endings across 5,400 steps. The [manifest](../../artifacts/phase_6b_2r/1796625774961/manifest.json) gives artifact IDs, training ranges, fingerprints and runtime (32.6 s for the measurements, refits and probes). Historical outputs were inputs. Alpha 0.10 is the replay reference. No agent training or holdout evaluation occurred.

## Measurement and transition checks

Every target matched the following chronological row within the same scenario, for 6,471 training and 2,157 validation transitions per fold. Features are current inlet, outlet, supply, return, IT power, nominal load and configuration. Action 2 lowers supply by 0.5 °C, action 1 holds, and action 0 raises it by 0.5 °C. The environment clips to train-derived bounds, predicts thermal and power outcomes, carries the proposed supply forward, and advances measured IT power and inlet exogenously. Command comparisons freeze other current inputs. Measured supply serves as a proxy for a hypothetical command.

Across 8,640 development observations the maximum absolute difference between recorded PUE and facility/IT power was 5.3e-15. Within-scenario Pearson correlations with supply ranged from -0.041 to 0.118 for power and -0.041 to 0.125 for PUE. These observational associations include feedback and serial dependence.

![Measured power by configuration and load](../../artifacts/phase_6b_2r/1796625774961/P_DC.png)

![Measured PUE by configuration and load](../../artifacts/phase_6b_2r/1796625774961/PUE.png)

Predicted PUE is a separate target. Its absolute discrepancy from predicted facility power divided by known positive **next-step** IT power follows (mean across scenario means and largest individual difference).

| variant | mean_abs | worst_abs |
|---|---|---|
| Monotone boosting (assumption) | 0.53813 | 2.14468 |
| Random forest (deltas) | 0.52653 | 2.60500 |
| Random forest (levels) | 0.51574 | 2.39700 |

## Held-out prediction accuracy

One-step MAE by fold, equally weighted by validation scenario. Power is in kW, temperatures in °C. [Scenario-level MAE, RMSE and signed bias](../../artifacts/phase_6b_2r/1796625774961/one_step.csv).

| fold | variant | Cooling Return Average | Outlet Avg Temp | PUE | P_DC |
|---|---|---|---|---|---|
| Duration-V2-1 | Boost | 0.77038 | 0.32809 | 0.24660 | 0.21008 |
| Duration-V2-1 | RF deltas | 0.88690 | 0.39806 | 0.30717 | 0.18416 |
| Duration-V2-1 | RF levels | 0.79956 | 0.41859 | 0.30522 | 0.15331 |
| Duration-V2-2 | Boost | 0.49973 | 0.39323 | 0.25729 | 0.16545 |
| Duration-V2-2 | RF deltas | 0.50671 | 0.36949 | 0.27024 | 0.17551 |
| Duration-V2-2 | RF levels | 0.44616 | 0.49665 | 0.19658 | 0.20453 |
| Duration-V2-3 | Boost | 0.47250 | 0.19044 | 0.32084 | 0.31013 |
| Duration-V2-3 | RF deltas | 0.40768 | 0.12862 | 0.38743 | 0.32387 |
| Duration-V2-3 | RF levels | 0.51523 | 0.20255 | 0.41360 | 0.30296 |
| Duration-V2-4 | Boost | 0.53689 | 1.14112 | 0.40145 | 0.16476 |
| Duration-V2-4 | RF deltas | 0.56440 | 0.52047 | 0.24527 | 0.15879 |
| Duration-V2-4 | RF levels | 0.63328 | 0.98215 | 0.28920 | 0.15311 |

Selected scenario one-step MAE:

| scenario | variant | Cooling Return Average | Outlet Avg Temp | PUE | P_DC |
|---|---|---|---|---|---|
| PlateTest_25percent | Boost | 0.55705 | 2.44443 | 0.79266 | 0.07463 |
| PlateTest_25percent | RF deltas | 0.58284 | 0.71913 | 0.30986 | 0.09641 |
| PlateTest_25percent | RF levels | 0.55249 | 2.02240 | 0.41220 | 0.07889 |
| PlateWallTest_50percent | Boost | 0.40867 | 0.11261 | 0.14058 | 0.20626 |
| PlateWallTest_50percent | RF deltas | 0.36961 | 0.12542 | 0.17821 | 0.15169 |
| PlateWallTest_50percent | RF levels | 0.41540 | 0.13080 | 0.20078 | 0.15099 |
| WallTest_75percent | Boost | 0.37685 | 0.09462 | 0.39297 | 0.18934 |
| WallTest_75percent | RF deltas | 0.40635 | 0.11104 | 0.37997 | 0.21305 |
| WallTest_75percent | RF levels | 0.30202 | 0.34053 | 0.16877 | 0.21692 |

Recursive predictions use non-overlapping ten-step windows. Supply, inlet and IT follow measurements while outlet and return predictions feed back. Plate25 MAE by horizon follows. [All recursive errors](../../artifacts/phase_6b_2r/1796625774961/recursive_errors.csv).

| variant | horizon | Cooling Return Average | Outlet Avg Temp | PUE | P_DC |
|---|---|---|---|---|---|
| Boost | 1 | 0.54331 | 2.45962 | 0.72038 | 0.04933 |
| Boost | 5 | 0.75825 | 2.70917 | 0.65300 | 0.06131 |
| Boost | 10 | 0.55837 | 2.62802 | 0.66930 | 0.06854 |
| RF deltas | 1 | 0.60513 | 0.72717 | 0.18438 | 0.12973 |
| RF deltas | 5 | 0.78818 | 0.82486 | 0.16084 | 0.05947 |
| RF deltas | 10 | 0.50468 | 0.77648 | 0.15954 | 0.06733 |
| RF levels | 1 | 0.51585 | 2.02680 | 0.28829 | 0.08046 |
| RF levels | 5 | 0.71244 | 3.39531 | 0.34388 | 0.06200 |
| RF levels | 10 | 0.52122 | 3.51468 | 0.37613 | 0.08449 |

## Paired command response

Support uses training-only scaling of the five numeric state values and load, training feature ranges, and same-configuration nearest neighbours excluding the probe scenario. The cutoff is the 95th percentile of training leave-scenario-out nearest distances for unclipped hold commands. All three commands must pass and avoid clipping for paired inference. This is analogue coverage. Exact held-out configuration/load combinations are absent by design.

Validation counts below show common pairs out of 719 starts. The last three columns refer to the warmer arm and may overlap. A no-op equals the clipped hold setting. [Full counts and effects](../../artifacts/phase_6b_2r/1796625774961/command_summary.csv) include both directions, hold, training and validation, supported-only and unfiltered estimates. [Observation-level support](../../artifacts/phase_6b_2r/1796625774961/command_pairs.csv.gz).

| fold | scenario | paired_n | n | n_clipped | n_noop | n_unsupported |
|---|---|---|---|---|---|---|
| Duration-V2-1 | BaselineTest_25percent | 586 | 719 | 45 | 4 | 11 |
| Duration-V2-1 | PlateTest_50percent | 463 | 719 | 54 | 26 | 220 |
| Duration-V2-1 | PlateTest_75percent | 0 | 719 | 54 | 26 | 719 |
| Duration-V2-2 | BaselineTest_50percent | 617 | 719 | 16 | 8 | 51 |
| Duration-V2-2 | PlateWallTest_25percent | 702 | 719 | 0 | 0 | 1 |
| Duration-V2-2 | WallTest_75percent | 719 | 719 | 0 | 0 | 0 |
| Duration-V2-3 | PlateWallTest_75percent | 651 | 719 | 0 | 0 | 0 |
| Duration-V2-3 | WallTest_25percent | 0 | 719 | 0 | 0 | 719 |
| Duration-V2-3 | WallTest_50percent | 685 | 719 | 0 | 0 | 2 |
| Duration-V2-4 | BaselineTest_75percent | 587 | 719 | 52 | 45 | 0 |
| Duration-V2-4 | PlateTest_25percent | 520 | 719 | 12 | 6 | 186 |
| Duration-V2-4 | PlateWallTest_50percent | 608 | 719 | 0 | 0 | 0 |

Training-only warmer-command means, weighted by supported time points. Training partitions overlap.

| fold | variant | pairs | total | mean Δ kW |
|---|---|---|---|---|
| Duration-V2-1 | Boost | 5038 | 6471 | -0.00041 |
| Duration-V2-1 | RF deltas | 5038 | 6471 | -0.00138 |
| Duration-V2-1 | RF levels | 5038 | 6471 | -0.00161 |
| Duration-V2-2 | Boost | 5548 | 6471 | -0.00001 |
| Duration-V2-2 | RF deltas | 5548 | 6471 | -0.00077 |
| Duration-V2-2 | RF levels | 5548 | 6471 | 0.00017 |
| Duration-V2-3 | Boost | 4930 | 6471 | 0.00215 |
| Duration-V2-3 | RF deltas | 4930 | 6471 | -0.00044 |
| Duration-V2-3 | RF levels | 4930 | 6471 | 0.00001 |
| Duration-V2-4 | Boost | 5471 | 6471 | 0.00030 |
| Duration-V2-4 | RF deltas | 5471 | 6471 | -0.00104 |
| Duration-V2-4 | RF levels | 5471 | 6471 | -0.00070 |

Selected held-out commands versus hold. Positive power differences mean higher predicted draw. A dash denotes insufficient coverage.

| Scenario | Model | Δ supply | Pairs | Δ kW | Δ PUE | Δ outlet °C | Δ return °C |
|---|---|---|---|---|---|---|---|
| WallTest_75percent | RF levels | -0.50000 | 719 | 0.00150 | -0.00016 | 0.00069 | 0.00242 |
| WallTest_75percent | RF levels | 0.50000 | 719 | -0.00101 | -0.00022 | -0.00046 | 0.00485 |
| WallTest_75percent | RF deltas | -0.50000 | 719 | 0.00076 | 0.00625 | -0.01657 | -0.00890 |
| WallTest_75percent | RF deltas | 0.50000 | 719 | -0.00150 | -0.00373 | 0.01729 | 0.00819 |
| WallTest_75percent | Boost | -0.50000 | 719 | 0.00072 | -0.00123 | -0.03002 | -0.01928 |
| WallTest_75percent | Boost | 0.50000 | 719 | -0.00056 | 0.00033 | 0.03667 | 0.02079 |
| PlateTest_25percent | RF levels | -0.50000 | 520 | -0.00088 | -0.00652 | -0.01544 | -0.00594 |
| PlateTest_25percent | RF levels | 0.50000 | 520 | 0.00307 | 0.01419 | 0.00758 | -0.00428 |
| PlateWallTest_50percent | RF levels | -0.50000 | 608 | 0.00482 | 0.00155 | -0.01152 | 0.00626 |
| PlateWallTest_50percent | RF levels | 0.50000 | 608 | -0.00575 | -0.00075 | 0.01381 | -0.00618 |
| PlateTest_25percent | RF deltas | -0.50000 | 520 | 0.00012 | -0.00513 | 0.00514 | 0.01443 |
| PlateTest_25percent | RF deltas | 0.50000 | 520 | 0.00069 | 0.00768 | -0.01310 | -0.02301 |
| PlateWallTest_50percent | RF deltas | -0.50000 | 608 | 0.00392 | 0.00423 | -0.01526 | 0.02525 |
| PlateWallTest_50percent | RF deltas | 0.50000 | 608 | -0.00388 | -0.00412 | 0.01628 | -0.03077 |
| PlateTest_25percent | Boost | -0.50000 | 520 | -0.00151 | -0.00122 | -0.01299 | -0.02089 |
| PlateTest_25percent | Boost | 0.50000 | 520 | 0.00189 | 0.00030 | 0.01150 | 0.01489 |
| PlateWallTest_50percent | Boost | -0.50000 | 608 | 0.00082 | 0.00144 | -0.02233 | -0.00990 |
| PlateWallTest_50percent | Boost | 0.50000 | 608 | -0.00024 | -0.00142 | 0.02406 | 0.01236 |

![Paired warmer-command estimates across scenarios](../../artifacts/phase_6b_2r/1796625774961/supported.png)

Subsequent effects use 12 seeded validation starts per scenario. After the first command all arms maintain their resulting settings. Comparisons require common initial support and survival of all three arms under original termination logic. Later simulated states can leave support. Starts can repeat. Plate25 warmer versus hold:

| variant | horizon | pairs | P_DC | PUE | Outlet Avg Temp | Cooling Return Average |
|---|---|---|---|---|---|---|
| Boost | 1 | 10 | 0.00266 | -0.00223 | 0.00000 | 0.00150 |
| Boost | 5 | 10 | 0.00006 | -0.00005 | 0.00268 | 0.00590 |
| Boost | 10 | 10 | 0.00024 | -0.00148 | 0.00268 | -0.02047 |
| RF deltas | 1 | 10 | -0.00083 | 0.01024 | -0.00671 | -0.01224 |
| RF deltas | 5 | 10 | -0.00014 | 0.02174 | 0.01736 | -0.00816 |
| RF deltas | 10 | 10 | -0.00357 | 0.00043 | 0.11003 | -0.00456 |
| RF levels | 1 | 10 | 0.01183 | 0.03014 | 0.03872 | 0.03102 |
| RF levels | 5 | 10 | -0.00276 | -0.07945 | 0.23741 | 0.05421 |
| RF levels | 10 | 10 | 0.00876 | -0.05482 | 0.29481 | 0.02584 |

[Raw trajectories](../../artifacts/phase_6b_2r/1796625774961/pulse.csv) · [All paired trajectory differences](../../artifacts/phase_6b_2r/1796625774961/pulse_summary.csv). Historical agent savings compare entire trajectories with different subsequent commands and state occupancy. A one-step contrast cannot establish the cause of those differences.

## State aggregation

Of 909 visited fold/algorithm/seed/encoded-state groups at alpha 0.10, 229 appeared in multiple validation scenarios, accounting for 5,564 of 10,800 replay steps. The table shows exposures, training visits for the chosen action and fallback fraction. [Within-state outlet and power ranges, visits and action counts](../../artifacts/phase_6b_2r/1796625774961/state_aliasing.csv). Distinct operating conditions may receive the same decision. Visit evidence alone cannot establish an optimal action.

| fold | algorithm | steps | shared_steps | median_chosen_visits | fallback_rate |
|---|---|---|---|---|---|
| Duration-V2-1 | Q-Learning | 1350 | 579 | 221.00000 | 0.01630 |
| Duration-V2-1 | SARSA | 1350 | 684 | 312.00000 | 0.01111 |
| Duration-V2-2 | Q-Learning | 1350 | 615 | 316.00000 | 0.00074 |
| Duration-V2-2 | SARSA | 1350 | 687 | 268.00000 | 0.00000 |
| Duration-V2-3 | Q-Learning | 1350 | 1239 | 184.50000 | 0.02889 |
| Duration-V2-3 | SARSA | 1350 | 1259 | 321.00000 | 0.01111 |
| Duration-V2-4 | Q-Learning | 1350 | 306 | 132.00000 | 0.01407 |
| Duration-V2-4 | SARSA | 1350 | 195 | 129.00000 | 0.01407 |

## Interpretation and next decision

The checked paths reproduced historical behavior and showed no verified alignment or propagation defect. Feedback-controlled supply, missing actuator variables and different operating distributions remain competing explanations. Tree fits differ in sensitivity. Boosting imposes monotonicity on thermal targets only. Independent power and PUE predictions can violate the observed identity. These results do not establish causal energy savings or deployment safety.

Keep alpha 0.10 as the comparison reference. Seek synchronized actuator/setpoint logs, meter definitions and acquisition timing for Plate at 25% load before attributing the simulated response to equipment. If independent measurements become available, compare matched operating periods and directions against these supported probes. RF levels is suitable for comparative simulation under matched inputs and the documented support limitations. The subsequent deadline study separately authorises a frozen final evaluation.

## Verification and reproduction

The diagnostic regression suite passed all 75 tests in 28.20 s. Ruff and Git whitespace checks passed. The repeatable driver contains a compatibility check for the subsequent fixed-baseline change; manifest.json records its hash at execution. One joblib warning concerned physical-core discovery on Windows. Tests used temporary synthetic fixtures. The guard blocks real reserved inputs and the AAU archive. From the balanced checkout in PowerShell, use a fresh output directory:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$scripts = 'artifacts/phase_6b_2r/1796625774961'
$out = Join-Path 'artifacts/phase_6b_2r' ([guid]::NewGuid().ToString())
python "$scripts/test_development.py"
python "$scripts/response.py" --out "$out"
python "$scripts/summarize.py" --data "$out" --report "$out/TRAINING_DURATION_PHASE_6B_2R.md"
python -m ruff check . "$scripts/response.py" "$scripts/summarize.py" "$scripts/test_development.py"
git diff --check
```
