# Training duration optimisation — Phase 2 progress

**6 December 2026 · Branch `feature/mixed-balanced-scenario-training` · Based on commit `4d6a101` · Changes are uncommitted.**

Phase 2 connects a study-specific configuration to the existing tabular trainer and experiment library. The trainer continues to use the same learning updates, safety encoder, greedy visit threshold, cooling environment and packed-tree predictor. Production study runs require an explicit call. Verification used synthetic training and a read-only split check on the real AAU rows.

## Files and responsibilities

| File | Change and reason |
|---|---|
| [configs/training_duration.json](../../configs/training_duration.json) | Defines the primary budgets, optional extension, seeds, model size, controller settings and exploration schedules independently of the dashboard and balanced presets. |
| [training.py](../../src/data_centre_rl/training.py) | Extracts the existing linear schedule into `epsilon_schedule` and adds fixed decay as an optional training argument. The trainer reads one value at the start of each episode. |
| [scenario_splits.py](../../src/data_centre_rl/scenario_splits.py) | Derives four disjoint validation sets from the existing scenario rotations. Checks development scenario identity, load and configuration before partitioning whole scenarios. |
| [experiments.py](../../src/data_centre_rl/experiments.py) | Routes the new fold names through existing training-only preparation. Exposes runtime reward weights, action deltas, supply bounds and terminal coefficient in the returned controller result. |
| [duration_study.py](../../src/data_centre_rl/duration_study.py) | Loads the profile, prepares a reusable fold context and connects one explicitly selected setting to the existing runner and persistent library. |
| [test_duration_study.py](../../tests/test_duration_study.py) | Exercises both schedules, invalid inputs, fold coverage, holdout isolation, optional-budget gating, fit reuse and saved effective settings. |
| [test_termination.py](../../tests/test_termination.py) | Adds a discounted-return regression using the existing environment and several early-exit times. |
| This document | Records Phase 2 decisions, checks and the proposed next phase. |

## Configuration and exploration

The main budgets are **300, 500, 1,000, 2,000 and 5,000 episodes**. The 10,000-episode extension requires both selecting that budget and explicitly enabling the optional budget in the adapter. Each episode has a 50-step horizon. Agent seeds are 42, 43 and 44. Each surrogate uses seed 42 and 50 estimators or boosting iterations as applicable.

Both algorithms use α = 0.10, γ = 0.90, initial ε = 1.00 and minimum ε = 0.05. The configuration sets `legacy_state=false` to select SafetyStateEncoder and `legacy_termination=false` to enable refined termination. It uses safe starts, three evaluation episodes per validation scenario, an outlet limit of 29 °C and serious excess strictly above 1.5 °C. The existing minimum of 10 visits, near-tie setting of 0.05 and training-derived Q initialisation apply. Supply bounds use the 1st and 99th percentiles of the fold's training observations.

| Training episodes | Proportional schedule reaches ε = 0.05 on episode | Fixed schedule reaches ε = 0.05 on episode |
|---:|---:|---:|
| 300 | 180 | 180 |
| 500 | 300 | 180 |
| 1,000 | 600 | 180 |
| 2,000 | 1,200 | 180 |
| 5,000 | 3,000 | 180 |
| 10,000 | 6,000 | 180 |

Episode numbers in the table start at one. The first episode uses the initial epsilon, the endpoint uses the minimum, and subsequent training episodes stay at the minimum. For fixed decay, a run shorter than 180 episodes uses the beginning of the same 180-episode schedule and stops early. This keeps early exploration comparable across budgets. For very small proportional budgets the historical endpoint convention applies: one episode uses only the initial epsilon, and two episodes use the initial and minimum values. Greedy evaluation remains separate from training exploration.

## Development folds and reuse

Each row lists validation configurations in increasing load order. The other nine development scenarios form that fold’s training partition. The real-data check found 6,480 training and 2,160 validation observations per fold.

| Fold | 25% validation | 50% validation | 75% validation |
|---|---|---|---|
| Duration-1 | Baseline | Plate | Wall |
| Duration-2 | PlateWall | Baseline | Plate |
| Duration-3 | Wall | PlateWall | Baseline |
| Duration-4 | Plate | Wall | PlateWall |

The four 100% scenarios are reserved for final evaluation after duration selection. Preprocessing and surrogate fitting use the nine training scenarios. Evaluation inherits their supply bounds and early-termination coefficient. Observations from the three validation scenarios support diagnostics and controller evaluation. The 100% scenarios have appeared in prior project work.

For a future approved experiment, call `prepare_fold(data, config, fold, variant)` once, retain the returned context, and pass it to `run_setting` for each independently trained agent. Prepare a fresh context when the data, fold, surrogate variant, model seed or estimator count changes. Reuse is in memory within a process.

Each call to `run_setting` creates a distinct library entry. Its `metadata.json` records the controller, episode count, horizon, schedule mode and parameters, first and last training epsilon, seeds, actual surrogate, estimator count, scenario lists, partition fingerprints and termination settings. Completed entries also record the encoder class and the environment’s actual reward weights, signed action deltas in °C, clipping bounds and terminal coefficient. The existing library stores controller outputs alongside the record. It uses `artifacts/saved_experiments` by default or the directory selected by `COOLING_RL_LIBRARY`.

## Verification and limits

- **62 tests passed** in 36.24 seconds: the previous 36 plus 26 new cases. The sole warning was the existing Windows physical-core detection fallback. Ruff and Git whitespace checks passed.
- A synthetic regression placed extreme power and supply values in validation and final rows. It verified that only the nine expected training scenarios reached the fitter, two controller runs shared one fit, and the saved training-derived bounds and terminal coefficient excluded those extremes.
- The discounted-return test uses γ = 0.90, a five-step horizon, safe cost 3 per step, training-derived terminal coefficient 5 and a serious outlet temperature of 31 °C. It checks exits on steps 1, 3 and 4 against their exact discounted cost and against safe continuation. All three early exits earned lower return. This is evidence for these conditions. Different future thermal costs can change the comparison.
- No duration matrix or extended AAU training was launched. Phase 2 establishes the configuration and test infrastructure. Coverage, convergence and changes in policy performance remain unmeasured.

## Windows PowerShell verification

From any directory, select the balanced worktree and isolate test outputs.

```powershell
Set-Location "$env:USERPROFILE\.codex\.chatgpt-projects\g-p-6af1e218cc308191b42294387c71a9aa\ML_Assignment-balanced"
$env:PYTHONPATH = (Resolve-Path .\src).Path
$env:COOLING_RL_LIBRARY = Join-Path $env:TEMP ("duration-test-" + [guid]::NewGuid())
Get-Content -Raw .\configs\training_duration.json
python -m pytest -q
python -m ruff check .
```

To compare the two schedules without fitting a model, print epsilon for the 1st, 180th, 300th and 500th episodes of a 500-episode budget.

```powershell
python -c "from data_centre_rl.training import epsilon_schedule; print({m: [epsilon_schedule(500, decay_mode=m)[i] for i in (0, 179, 299, 499)] for m in ('proportional', 'fixed')})"
```

## Proposed Phase 3, pending approval

Extend the existing per-episode training record with total reward, mean reward per executed step, power, PUE, outlet temperatures, violation count and share, episode length and end reason, switching, epsilon, visited and trusted state-action counts and elapsed time. Keep the existing chart columns compatible. Add configurable 50- and 100-episode moving averages and a fixed development-state probe for measuring policy change. Validate the extended history on short synthetic runs before seeking approval for longer experiments.
