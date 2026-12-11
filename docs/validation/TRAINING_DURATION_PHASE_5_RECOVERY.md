# Phase 5 recovery — grouped development validation

## Dataset and provenance

PlateTest at 50% and 75% has the same four temperature traces at all 720 aligned timestamps, including all 719 one-step thermal targets. Electrical measurements differ. In the original design, Duration-1 and Duration-2 each validated one Plate scenario while training on the other. Their performance results, including the Phase 4 pilot and interrupted Stage A runs, are unsuitable for independent thermal generalisation claims. Their execution records remain available in the [Phase 5 integrity report](TRAINING_DURATION_PHASE_5.md).

The supplied archive contains scenario CSVs only. The four files involved in the two groupings match their archive members byte for byte. The second checkout's Plate 75% CSV also matches. The local inventory and documentation supplied no independent replacement or acquisition record explaining the overlap. Its cause remains unresolved.

## Development partitions

| Fold | 25% validation | 50% validation | 75% validation |
|---|---|---|---|
| Duration-V2-1 | Baseline | Plate | Plate |
| Duration-V2-2 | PlateWall | Baseline | Wall |
| Duration-V2-3 | Wall | Wall | PlateWall |
| Duration-V2-4 | Plate | PlateWall | Baseline |

Each fold trains on the other nine development scenarios. Grouping the two Plate scenarios keeps identical targets together. Grouping Wall 25% and PlateWall 75% keeps their identical inlet sequence together as a precaution. Their target sequences differ. All four 100% scenarios remain reserved.

## Implementation

- [Split definitions](../../src/data_centre_rl/scenario_splits.py) retain the historical identifiers and register four new names. The [study configuration](../../configs/training_duration.json) selects the revised folds by default.
- The [integrity check](../../src/data_centre_rl/duration_integrity.py) compares each pair of development traces in timestamp order. It checks the two next-step target sequences individually and records identical full inlet and supply input sequences separately. A separated target match blocks the run. The two designated groups must also stay together in every V2 partition.
- The [runner](../../scripts/run_training_duration.py) saves the audit before looking for reusable artifacts or preparing a fitted context. Its existing identity covers the fold name, member scenarios, data fingerprints, effective settings and implementation digest. V2 therefore calculates fresh surrogates, bounds, training penalties, agents, probes and baseline evaluations. The preprocessor and surrogate receive training transitions. The encoder bounds, initial Q values, terminal penalty and fixed probe states derive from training data. Evaluation receives the trained surrogate and training-derived penalty and bounds.
- The [runner tests](../../tests/test_duration_runner.py) exercise target and input detection separately, rejection before fitting, incompatible identities and grouped-fold coverage. The earlier success-path fixture now supplies distinct synthetic target trajectories to each scenario. The safe production behavior would reject its former copies.

The audit detects exact complete sequences with aligned timestamps. Partial duplication, lagged matches, transformed signals and common acquisition conditions can still create dependence. Scenarios within a grouped fold can also share information with each other. Treat the grouped folds as the validation units when assessing variation.

## Reproducing the checks in Windows PowerShell

From the root of the balanced checkout:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q
python -m ruff check .
git diff --check
$pilot = @('--pilot','--variants','levels','--folds','Duration-V2-1','--seeds','42','--budgets','20','300')
python scripts/run_training_duration.py @pilot --resume --execute
python scripts/run_training_duration.py @pilot --resume --execute
python scripts/run_training_duration.py --resume --dry-run
```

## Verification results

All 75 tests passed in 38.44 seconds, including the 73 existing cases. Windows emitted one physical-core detection warning. Ruff and the Git whitespace check passed. The real-data preflight compared 66 development pairs. It found the two documented matches and zero cross-partition conflicts. Each fold has 6,480 training and 2,160 validation observations.

The levels forest used 50 trees and seed 42. All four agents started independently, used seed 42, proportional epsilon decay and a 50-step horizon. One fit served all six evaluations. All controllers evaluated the same nine scenario, start-row and episode combinations. Each completed all 450 steps with zero violating steps and zero episodes over the limit. Switching is the percentage of consecutive actions that differed within episodes.

| Controller | Training episodes | Mean facility kW | Saving vs hysteresis | Switching | Train/setup s | Evaluation s |
|---|---:|---:|---:|---:|---:|---:|
| Stateful hysteresis | 0 | 1.99816 | 0.00% | 0.23% | <0.001 | 0.113 |
| Stateless rule | 0 | 1.99190 | 0.31% | 3.63% | <0.001 | 0.116 |
| Q-Learning | 20 | 1.97217 | 1.30% | 0.00% | 0.309 | 0.128 |
| SARSA | 20 | 1.97249 | 1.28% | 6.58% | 0.303 | 0.125 |
| Q-Learning | 300 | 1.97020 | 1.40% | 28.57% | 2.979 | 0.121 |
| SARSA | 300 | 1.95021 | 2.40% | 16.78% | 3.279 | 0.133 |

The runner recorded 11.88 seconds and zero failures. Saved histories contain exactly 20 or 300 episodes. Policy probes were present at episode 20 for the smoke tests and at every 50 episodes through 300 for the other runs. Resume verified all six artifacts, required zero fits and reproduced both CSV summaries byte for byte. These are simulated outcomes from one fold and one seed. The 20-episode runs serve as smoke tests. The pilot cannot establish a preferred duration or an improvement over the historical fold.

[Pilot manifest](../../artifacts/duration_studies/2026-12-06-ea1d5d9276784534b9b18c8a92ba49e8/manifest.json) · [Run summary and artifact IDs](../../artifacts/duration_studies/2026-12-06-ea1d5d9276784534b9b18c8a92ba49e8/run_summary.csv) · [Scenario results](../../artifacts/duration_studies/2026-12-06-ea1d5d9276784534b9b18c8a92ba49e8/scenario_summary.csv) · [Resume record](../../artifacts/duration_studies/2026-12-06-cbdf5972f15e4828b5606852376fa829/execution.json)

## Primary study preparation

The full V2 dry run planned 360 independent RL runs and 72 baseline evaluations. Only the two revised 300-episode agents and their two rules qualified for reuse. There are 358 agents and 70 baselines remaining, requiring 12 fits when grouped in one invocation. The estimate is 110 minutes of training, 114 minutes total and 738 MB of additional artifact storage. These estimates extrapolate one levels-forest pilot. Delta forests and monotone boosting can have different costs.

After approval, start with the levels forest at 300, 500 and 1,000 episodes across four V2 folds and three seeds. Verify matched starts, completion, power, both thermal violation measures and resource usage before extending to 2,000 and 5,000 episodes. Then complete the two remaining variants with the same settings. Use only V2 identities throughout. Selection requires fold- and seed-level comparisons and comparable service.

[Primary dry-run manifest](../../artifacts/duration_studies/2026-12-06-28e8cdcc11e54cf7a3dc23881d1c60da/manifest.json) · [Four-fold integrity audit](../../artifacts/duration_studies/2026-12-06-28e8cdcc11e54cf7a3dc23881d1c60da/integrity.json)
