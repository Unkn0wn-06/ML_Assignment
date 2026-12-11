# Phase 4 — Automated training duration runner

## Running on Windows

From PowerShell in the balanced worktree:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$pilot = @('--pilot','--variants','levels','--folds','Duration-1','--seeds','42','--budgets','20','300')
python scripts/run_training_duration.py @pilot --dry-run
python scripts/run_training_duration.py @pilot --resume --execute
python scripts/run_training_duration.py --resume --dry-run
```

The last command prepares the primary study manifest. Planning is the default. Only an explicit `--execute` starts evaluations or training. Repeating an execution without `--resume` creates fresh independent results. Each invocation has its own output folder.

| Arguments | Effect |
|---|---|
| `--config`, `--data-dir`, `--output` | Study JSON, extracted AAU CSV folder and parent directory for manifests and summaries. Individual artifacts use the existing saved library, configurable with `COOLING_RL_LIBRARY`. The manifest identifies both locations. |
| `--budgets`, `--algorithms`, `--variants`, `--folds`, `--seeds` | Space-separated selections. Algorithms are Q-Learning and SARSA. Variant aliases are levels, deltas and monotone. The two rules are automatically included once per applicable evaluation group. |
| `--surrogate-seed`, `--schedules` | Override the surrogate seed or select proportional and/or fixed decay. Identical schedules at the 300-episode default are canonicalised to a single run. |
| `--probe-interval`, `--moving-windows`, `--no-monitoring` | Override diagnostics while retaining the study defaults otherwise. These settings enter the learned controller’s identity. |
| `--pilot`, `--optional` | Permit explicit selection of 20 or 10,000 episodes respectively. Neither flag adds a budget by itself. |
| `--dry-run`, `--execute`, `--resume` | Plan, execute, or reuse compatible complete results when planning or executing. |

## Implementation and audit trail

[Runner](../../scripts/run_training_duration.py) constructs a manifest before fitting, groups settings by fold and surrogate, prepares a context lazily, and passes that context to each independent controller. The [duration adapter](../../src/data_centre_rl/duration_study.py) uses the existing training and evaluation functions and saves the trained agent as an optional research checkpoint in the normal library. There is no warm start. The [experiment orchestrator](../../src/data_centre_rl/experiments.py) records validation time and the actual eligible-start counts from the evaluation environment. The [summary module](../../src/data_centre_rl/duration_results.py) produces one CSV row per setting and separate rows for each validation scenario. [Runner tests](../../tests/test_duration_runner.py) cover planning, configuration gates, fit reuse, fresh agents, matching and recovery.

Each entry records a SHA-256 identity covering controller and surrogate, seeds, budget, effective schedule, hyperparameters, safety settings, training-derived penalty and bounds, partition memberships and content fingerprints, implementation digest and library versions. A change in these inputs conservatively invalidates reuse. Validation is confined to the three development scenarios assigned to the fold. Surrogate preprocessing, fit, bounds, initial Q-values and monitoring probes use the remaining nine development scenarios.

Each job has a `manifest.json` and one atomic `runs/<identity>.json` record per setting. Records progress through pending, running and completed or failed. The artifact UUID maps to the saved library. Resume checks the identity, metadata, required file types and recorded file hashes, including the trained agent and the probe history when enabled. A failed, interrupted or damaged run is restarted from its seed in a fresh artifact directory. Other completed settings survive. A resumed invocation can need one new surrogate fit for each group with unfinished work. Concurrent invocations may perform duplicate work but use distinct job and artifact IDs.

The summary uses episode means for power, PUE, reward per step and switching rate. It reports both the count-weighted pooled violating-step percentage and the mean of per-episode percentages. Hysteresis pairing requires the same scenario, seed, episode, start row and horizon. The all-start power saving enters the three-condition benchmark alongside both safety measures. A separate matched-full-horizon column reports equivalent service, accompanied by the number of pairs. Completion is the percentage reaching the requested step count. Early thermal exits and data-end truncations have separate counts. Energy is an estimate from mean facility kW, executed steps and the verified two-minute interval. Excluded scenarios remain visible in the scenario table.

## Verified pilot and full-study plan

The AAU pilot used Duration-1, the levels surrogate with 50 estimators, agent and surrogate seed 42, proportional decay and a horizon of 50. One surrogate fit served all six controllers. Each controller evaluated the same three starts in each of BaselineTest at 25% load, PlateTest at 50% and WallTest at 75%. These scenarios had 670, 460 and 666 eligible starts respectively. All nine episodes per controller reached 50 steps, so the all-start and matched-full savings agree. Positive saving means lower mean facility power than the hysteresis rule.

| Controller | Training episodes | Mean kW | Saving % | Episodes violating % | Steps violating % | Train s | Evaluate s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule with hysteresis | 0 | 2.0510 | 0.000 | 11.11 | 0.44 | <0.001 | 0.103 |
| Rule without hysteresis | 0 | 2.0513 | −0.013 | 11.11 | 0.44 | <0.001 | 0.102 |
| Q-Learning | 20 | 2.0546 | −0.172 | 11.11 | 1.33 | 0.274 | 0.113 |
| SARSA | 20 | 2.0554 | −0.216 | 11.11 | 1.33 | 0.259 | 0.107 |
| Q-Learning | 300 | 2.0552 | −0.202 | 22.22 | 1.56 | 2.858 | 0.116 |
| SARSA | 300 | 2.0580 | −0.341 | 11.11 | 0.22 | 2.770 | 0.109 |

The pilot took 15.30 seconds wall clock, including interpreter startup. The runner recorded 10.86 seconds internally and zero failures. Both 300-episode controllers used slightly more power than the hysteresis baseline. SARSA had one violating step across 450 evaluated steps, compared with two for the baseline. None met the joint benchmark. The 20-episode runs verify the pipeline only. One fold, one seed and nine matched starts cannot establish a training-duration trend.

The [pilot manifest](../../artifacts/duration_studies/2026-12-06-07bfc825242e4a03820592a8f04f5794/manifest.json) identifies the configured library. The [run CSV](../../artifacts/duration_studies/2026-12-06-07bfc825242e4a03820592a8f04f5794/run_summary.csv) identifies each saved experiment by artifact ID and includes training coverage and probe diagnostics. The [scenario CSV](../../artifacts/duration_studies/2026-12-06-07bfc825242e4a03820592a8f04f5794/scenario_summary.csv) contains the scenario-specific comparisons. The [resume invocation](../../artifacts/duration_studies/2026-12-06-7b9515653a2f46879967a682c1bfe2d9/manifest.json) reused all six artifacts, performed zero fits and reproduced the run CSV byte for byte.

### Verification

The full automated suite passed all 73 tests in 29.81 seconds, including the 70 existing tests and three new runner tests. The suite emitted one Windows CPU-count detection warning. Ruff and the Git whitespace check passed. During implementation a lint issue and the per-run failure-handling boundary were corrected before the real pilot.

### Full primary study estimate

The [dry-run manifest](../../artifacts/duration_studies/2026-12-06-bd470afbac3c4aa39df366a36bd889d3/manifest.json) covers 360 independent RL runs (two algorithms × five budgets × three seeds × four folds × three variants) and 72 matched baseline evaluations. The primary grid permits at most 31,680,000 training steps. Resume found four compatible results, leaving 358 RL runs and 70 baselines. Running the remainder together needs 12 in-memory surrogate fits. Splitting it across invocations can add fits.

The measured pilot rates project about 99 minutes of training, 103 minutes total including fitting and evaluation, and 739,485,951 bytes (about 705 MiB) of additional storage. These are estimates for the remaining work. Actual time depends on episode lengths, tree prediction speed, probe frequency, artifact writes and machine load. The pilot timed only one levels model. Delta and monotone model costs, history growth at larger budgets and variation across folds remain unmeasured.

### Proposed Phase 5 execution order

1. After approval, run the levels variant at 300, 500 and 1,000 episodes across the four development folds and all three seeds, resuming the verified 300-episode results. Check matched starts, completion, safety and power against both rules.
2. Extend levels to 2,000 and 5,000 episodes. Complete the same primary grid for deltas and monotone. Group pending settings by fold and variant to reuse fits. Compare measured runtime and disk growth with the pilot projection after the first group.
3. Run the fixed 180-episode decay control separately. Reuse the equivalent 300-episode schedule. Treat 10,000 episodes as an optional extension requiring a separate decision.
4. Review fold- and seed-level results before selecting a duration. Keep all four 100% load scenarios reserved until the selection is locked.
