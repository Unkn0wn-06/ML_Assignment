# Phase 6B.2 — Learning rate and failure diagnostics

## Decision

Keep Q-Learning at alpha 0.10 as the development reference. At 0.20 its mean saving fell from 1.005% to 0.658%, switching rose from 24.83% to 41.67%, and two of 108 evaluation episodes crossed the outlet limit. SARSA gained 0.050 percentage points of mean saving but also switched more often and had two violating episodes versus one at alpha 0.10. All 216 new evaluation episodes completed the full horizon. Eleven of the 24 new runs passed the numerical benchmark; thirteen missed it.

Neither algorithm at any of the three rates qualified across all four folds. Raising alpha did not resolve the fold 2 savings shortfall or the fold 4 power and safety issues. Further learning-rate tuning on these same folds is poorly justified. Prioritise checking the surrogate’s response to supply changes on Plate 25% against independent measurements if available before further optimisation. Keep the 100% holdout reserved and the final model choice open.

The final resume verification found all 24 new agents and 24 rules compatible, with zero pending settings. [Final verification manifest](../../artifacts/duration_studies/2026-12-07-c4c46c31243f4cc386bf82bc9d355011/manifest.json)

## Diagnostic gate before training

The 48 saved agents at alpha 0.05/0.10 and 24 rule records supplied 32,400 decisions. For each episode the investigation reconstructed the initial observation from its saved source row and subsequent observations from the preceding transition. It replayed the saved policies, verified every action and every learned fallback flag, and checked start rows, step alignment, exogenous inlet/load paths, clipped supply commands and predictions before the first action difference. No material discrepancy was detected. This verifies policy replay on saved observations; the surrogate was not independently refitted for this diagnostic.

The safety state encodes outlet margin, change since the previous reading, position in the training supply range and the preceding action. The step export includes the reconstructed state, selected action's checkpoint visit count and number of actions with at least ten visits. Rules have no learned state or visits. The records contain averaged temperatures, facility power and independently predicted PUE. They lack per-rack thermal readings, separately metered cooling power and physical actuator feedback.

### PlateTest at 25% load

| Controller | Alpha | Supply °C | Outlet °C | Margin °C | Facility kW | PUE | Increase cooling % | Maintain % | Switch % | Fallback % |
|---|---|---|---|---|---|---|---|---|---|---|
| Q-Learning | 0.05 | 23.972 | 27.991 | 1.009 | 2.002 | 2.484 | 2.889 | 76.889 | 29.252 | 2.667 |
| Q-Learning | 0.1 | 23.060 | 28.011 | 0.989 | 2.005 | 2.469 | 9.556 | 66.889 | 52.154 | 2.222 |
| Rule-based | — | 18.163 | 27.823 | 1.177 | 1.974 | 2.527 | 72.667 | 27.333 | 1.587 | — |
| Rule-based (no hysteresis) | — | 18.163 | 27.823 | 1.177 | 1.974 | 2.527 | 72.667 | 27.333 | 1.587 | — |
| SARSA | 0.05 | 24.113 | 28.246 | 0.754 | 2.015 | 2.420 | 1.111 | 75.111 | 48.753 | 1.333 |
| SARSA | 0.1 | 22.880 | 28.036 | 0.964 | 2.009 | 2.446 | 14.222 | 75.333 | 35.374 | 2.000 |

The two rule controllers produced the same measured trajectory summaries here. Both learned policies generally held warmer setpoints while consuming more simulated facility power. For Q-Learning at 0.10, the chosen action averaged 294 training visits, an average 2.93 of three actions were trusted, and only 2.22% of decisions fell back. Thus frequent fallback or routinely commanding extra cooling cannot explain the mean excess on this scenario.

At the first action difference from hysteresis in eight of the nine Q-Learning 0.10 episodes, the preceding simulated path was identical. The applied supply was 0.50 °C warmer on average and the immediate facility prediction was 0.0022 kW higher on average. Across all 450 steps the differences were +4.897 °C and +0.0313 kW. The first comparison isolates the immediate response in the simulator; subsequent steps mix setpoint and thermal-history effects. This supports a policy–surrogate interaction. The records cannot separate physical cooling energy from other facility loads or establish that warmer supply causes higher power in the real room.

### Comparison across folds

At alpha 0.10, Q-Learning saved 0.0425 and 0.0431 kW on average in folds 1 and 3. Fold 2 saved only 0.0078 kW: gains on Baseline 50% (0.0250 kW) and PlateWall 25% (0.0057 kW) were partially offset on Wall 75% (+0.0073 kW). Fold 4 increased mean power by 0.0145 kW, mainly on Plate 25% (+0.0313 kW) and PlateWall 50% (+0.0132 kW). Baseline 75% changed by −0.0012 kW. A positive difference here means the agent consumed more power than hysteresis. Diagnose these scenario-specific simulator responses before generalising a policy change.

![Matched Plate replay](../../artifacts/phase_6b_2/1796625273461/matched_replay.png)

| Fold | Historical controller | Alpha | Supply °C | Outlet °C | Facility kW | PUE | Switched % | Fallback % |
|---|---|---|---|---|---|---|---|---|
| Duration-V2-2 | Q-Learning | 0.05 | 18.500 | 26.612 | 1.985 | 2.643 | 13.605 | 0.519 |
| Duration-V2-2 | Q-Learning | 0.1 | 19.657 | 26.635 | 1.988 | 2.648 | 24.792 | 0.074 |
| Duration-V2-2 | Rule-based | — | 17.886 | 26.601 | 1.996 | 2.686 | 6.500 | — |
| Duration-V2-2 | Rule-based (no hysteresis) | — | 18.529 | 26.647 | 1.993 | 2.670 | 20.559 | — |
| Duration-V2-2 | SARSA | 0.05 | 19.074 | 26.639 | 1.989 | 2.650 | 41.875 | 0.222 |
| Duration-V2-2 | SARSA | 0.1 | 18.691 | 26.618 | 1.987 | 2.650 | 36.054 | 0.000 |
| Duration-V2-4 | Q-Learning | 0.05 | 20.414 | 26.821 | 1.979 | 2.661 | 15.722 | 1.259 |
| Duration-V2-4 | Q-Learning | 0.1 | 19.978 | 26.867 | 1.983 | 2.663 | 22.525 | 1.407 |
| Duration-V2-4 | Rule-based | — | 18.312 | 26.819 | 1.969 | 2.676 | 0.605 | — |
| Duration-V2-4 | Rule-based (no hysteresis) | — | 18.329 | 26.818 | 1.969 | 2.676 | 1.209 | — |
| Duration-V2-4 | SARSA | 0.05 | 20.794 | 26.949 | 1.985 | 2.644 | 19.199 | 2.000 |
| Duration-V2-4 | SARSA | 0.1 | 20.108 | 26.873 | 1.984 | 2.655 | 27.589 | 1.407 |

## Study configuration and verification

Candidate and both control manifests were compared before fitting. Only the learner's alpha and its identity differed. The rule identities matched exactly. Each new agent started independently at alpha 0.20 and trained for 1,000 episodes using RF levels, 50 trees, surrogate seed 42, agent seeds 42–44, gamma 0.90, 50-step horizon and proportional epsilon decay from 1.00 to 0.05 over 600 episodes. The default configuration, simulator, reward and algorithms were preserved.

The Duration-V2 preflight found no partition conflicts among 66 development pairs. Each fold retained nine training and three validation scenarios. Preprocessing, forest, bounds, terminal coefficient, initial Q-value and probes derive from the training partition. The outlet limit was 29 °C; serious termination remained strictly above 30.5 °C. All 100% scenarios stayed reserved. The audit found 48 compatible historical agents and 24 distinct rules. The new-arm dry run required four fits and exactly 24 agents.

All 75 tests passed in 28.01 seconds with one Windows physical-core detection warning. Ruff and the Git whitespace check passed. Four concurrent fold invocations executed 24 new agents with zero failures in 1.79 minutes wall time, including worker startup and export. New artifacts occupied 41.4 MiB. Training totalled 6.23 worker minutes, evaluation 4.8 worker seconds and preparation for four shared fits 5.5 worker seconds.

The verification checked 72 unique agent artifacts, actual checkpoint alpha, saved gamma and visit threshold, training/validation fingerprints, 1,000 consecutive episode records and every epsilon value. All controllers had nine identically paired scenario, seed, episode, horizon and start-row combinations per setting.

## Results on matched starts

Means weight each fold/seed setting equally. A numerical pass requires at least 1% less mean facility power than matched hysteresis and no increase in either episode or pooled step violation rate. The pooled measure weights executed steps within each run. Qualification additionally requires fold-average completion at least equal to the baseline and at least 1% saving on matched full-horizon pairs, in all four folds.

| Agent | Alpha | kW | Saving vs hysteresis % | Saving vs threshold % | Violating episodes % | Pooled steps % | Completion % | Full saving % | Pass / 12 | Folds / 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Q-Learning | 0.05 | 1.955 | 0.861 | 0.628 | 0.000 | 0.000 | 100.000 | 0.861 | 5 | 2 |
| Q-Learning | 0.1 | 1.952 | 1.005 | 0.773 | 0.000 | 0.000 | 100.000 | 1.005 | 6 | 2 |
| Q-Learning | 0.2 | 1.959 | 0.658 | 0.425 | 1.852 | 0.037 | 100.000 | 0.658 | 6 | 2 |
| SARSA | 0.05 | 1.957 | 0.786 | 0.554 | 0.926 | 0.019 | 100.000 | 0.786 | 6 | 2 |
| SARSA | 0.1 | 1.957 | 0.790 | 0.557 | 0.926 | 0.019 | 100.000 | 0.790 | 6 | 2 |
| SARSA | 0.2 | 1.955 | 0.840 | 0.608 | 1.852 | 0.037 | 100.000 | 0.840 | 5 | 2 |

| Agent | Alpha | Switching % | Visited pairs % | Trusted pairs % | Probe fallback % | Probe policy change % | Validation reward/step |
|---|---|---|---|---|---|---|---|
| Q-Learning | 0.05 | 15.401 | 92.678 | 76.766 | 18.277 | 21.938 | -3.205 |
| Q-Learning | 0.1 | 24.830 | 92.455 | 76.698 | 18.210 | 25.404 | -3.209 |
| Q-Learning | 0.2 | 41.667 | 92.541 | 76.595 | 18.221 | 26.814 | -3.217 |
| SARSA | 0.05 | 23.432 | 92.455 | 76.612 | 18.613 | 21.967 | -3.210 |
| SARSA | 0.1 | 29.743 | 92.747 | 76.492 | 18.677 | 24.723 | -3.213 |
| SARSA | 0.2 | 37.547 | 92.593 | 77.298 | 18.046 | 26.077 | -3.212 |

### New arm by fold

| Agent | Fold | Saving % | Matched-full saving % | Episode violation Δ pp | Pooled step Δ pp | Qualified |
|---|---|---|---|---|---|---|
| Q-Learning | Duration-V2-1 | 1.909 | 1.909 | 0.000 | 0.000 | True |
| Q-Learning | Duration-V2-2 | 0.432 | 0.432 | 0.000 | 0.000 | False |
| Q-Learning | Duration-V2-3 | 1.417 | 1.417 | 0.000 | 0.000 | True |
| Q-Learning | Duration-V2-4 | -1.128 | -1.128 | 7.407 | 0.148 | False |
| SARSA | Duration-V2-1 | 2.464 | 2.464 | 0.000 | 0.000 | True |
| SARSA | Duration-V2-2 | 0.530 | 0.530 | 0.000 | 0.000 | False |
| SARSA | Duration-V2-3 | 1.292 | 1.292 | 0.000 | 0.000 | True |
| SARSA | Duration-V2-4 | -0.926 | -0.926 | 7.407 | 0.148 | False |

![Three learning rates by fold](../../artifacts/phase_6b_2/1796625273461/rate_comparison.png)

### Worst scenarios and variability

| Agent | Lowest-saving scenario | Saving % | Largest pooled violation rate % |
|---|---|---|---|
| Q-Learning | PlateTest_25percent | -2.899 | 0.444 |
| SARSA | PlateTest_25percent | -2.522 | 0.444 |

SDs below describe paired changes in percentage-point savings between 0.20 and 0.10. Fold SD uses four seed-averaged differences; seed SD uses three fold-averaged differences.

| Agent | Mean saving Δ pp | Fold SD | Seed SD |
|---|---|---|---|
| Q-Learning | -0.347 | 0.362 | 0.256 |
| SARSA | 0.050 | 0.593 | 0.262 |

## Artifacts and reproduction

[All configurations](../../artifacts/phase_6b_2/1796625273461/configuration_summary.csv) · [72 agents](../../artifacts/phase_6b_2/1796625273461/agent_runs.csv) · [24 rule controls](../../artifacts/phase_6b_2/1796625273461/rule_controls.csv) · [Fold results](../../artifacts/phase_6b_2/1796625273461/fold_summary.csv) · [Seed results](../../artifacts/phase_6b_2/1796625273461/seed_means.csv) · [Paired run differences](../../artifacts/phase_6b_2/1796625273461/paired_runs.csv) · [Paired scenario differences](../../artifacts/phase_6b_2/1796625273461/paired_scenarios.csv) · [Trajectory summaries by fold](../../artifacts/phase_6b_2/1796625273461/diagnostic_fold.csv) · [Trajectory summaries by scenario](../../artifacts/phase_6b_2/1796625273461/diagnostic_scenario.csv) · [Reconstructed step records](../../artifacts/phase_6b_2/1796625273461/diagnostic_steps.csv.gz) · [Candidate configuration](../../artifacts/phase_6b_2/1796625273461/alpha_020.json) · [Execution manifests](../../artifacts/phase_6b_2/1796625273461/jobs.json) · [Timing and storage](../../artifacts/phase_6b_2/1796625273461/runtime.csv)

[0.10 control manifest](../../artifacts/duration_studies/2026-12-07-ea947699244b4691a6ffff05d6185875/manifest.json) · [0.05 control manifest](../../artifacts/duration_studies/2026-12-07-58804171782d4572a7dd3c2869bc0111/manifest.json) · [0.20 preflight manifest](../../artifacts/duration_studies/2026-12-07-3fb1439db1694a2bb4eef80941feaae7/manifest.json)

From the balanced checkout, the diagnostics used the verified saved controls before the candidate was executed. The equivalent runner commands below use one fold per invocation.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q
python -m ruff check .
git diff --check
$opts = @('--variants','levels','--budgets','1000','--schedules','proportional','--resume')
$cfg = 'artifacts/phase_6b_2/1796625273461/alpha_020.json'
python scripts/run_training_duration.py @opts --dry-run
python scripts/run_training_duration.py @opts --config 'artifacts/phase_6b_1/1796624755909/alpha_005.json' --dry-run
python scripts/run_training_duration.py @opts --config $cfg --dry-run
python artifacts/phase_6b_2/1796625273461/diagnose.py
foreach ($i in 1..4) { python -u scripts/run_training_duration.py @opts --config $cfg --folds "Duration-V2-$i" --execute }
```

Repeated starts, related scenarios and overlapping training partitions limit independent evidence. This study describes simulated validation performance and cannot establish convergence or causal facility savings.
