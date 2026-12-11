# Phase 5 — Stage A validation integrity stop

The approved execution gate triggered during Stage A. The development files for Plate at 50% and 75% load contain identical inlet, outlet, cooling supply and cooling return temperatures at every one of their 720 aligned timestamps. This gives the surrogate access to the same 719 consecutive thermal target transitions through a training scenario when validating on the other. The two electrical traces differ. The overlap compromises the thermal generalisation claim and the joint benchmark used to select a duration.

## Evidence and scope

The audit compared all 66 pairs of the 12 development scenarios, aligning by unique time and checking seven columns. For the Plate pair, the 75% file's IT power exceeds the 50% file's by 0.105204–0.105324 kW and facility power by 0.150993–0.151153 kW. All four thermal differences are exactly zero throughout. Duration-1 validates Plate 50% while training with Plate 75%. Duration-2 reverses their roles. The Phase 4 pilot used Duration-1, so its runtime and execution checks remain useful, but its performance numbers have the same limitation.

PlateWall 75% and Wall 25% also share all 720 inlet readings. Their outlet and cooling traces differ. The shared inlet alone could reflect a common input. Treat its provenance as a separate question from the duplicate thermal targets. These two scenarios are assigned to Duration-4 and Duration-3 respectively. All four extracted files matched the corresponding members of the supplied AAU archive byte for byte. The audit establishes the numerical overlap. Its origin remains unknown.

[Development pairwise audit CSV](../../artifacts/duration_studies/2026-12-06-d4e45790af494c5b8cad92851105a4e2/integrity_audit/development_overlap.csv)

## Execution record

The preflight found 95 GiB free. An initial test collection picked up the sibling checkout. After setting the source path to this worktree, all 73 tests passed in 38.89 seconds, with one Windows physical-core detection warning. The runner used the Phase 4 settings: levels forest, 50 trees, surrogate seed 42, proportional exploration, 50-step horizon, and unchanged safety, learning and reward settings. Stage A requested both agents, seeds 42–44, four folds and budgets of 300, 500 and 1,000.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q
python scripts/run_training_duration.py --help
python scripts/run_training_duration.py --variants levels --budgets 300 500 1000 --resume --dry-run
python -u scripts/run_training_duration.py --variants levels --budgets 300 500 1000 --resume --execute
```

| Stage A status | RL runs | Rule evaluations |
|---|---:|---:|
| Previously completed and reused | 2 | 2 |
| Newly completed | 7 | 2 |
| Interrupted | 1 | 0 |
| Pending | 62 | 20 |
| Recorded failures | 0 | 0 |

Thirteen of the 96 Stage A settings have complete artifacts. The interruption occurred during the 500-episode SARSA run on Duration-1, seed 43. Its manifest record still says running because the process was stopped externally. It has no verified completion. The last completed checkpoint reported 52.70 seconds elapsed. The nine new completed records used 10,328,060 bytes and recorded 45.42 seconds of controller training/setup and 1.08 seconds for their shared surrogate preparation. An exact end-to-end runtime was unavailable after interruption.

[Stage A manifest](../../artifacts/duration_studies/2026-12-06-d4e45790af494c5b8cad92851105a4e2/manifest.json) · [Partial run summary](../../artifacts/duration_studies/2026-12-06-d4e45790af494c5b8cad92851105a4e2/integrity_audit/run_summary.csv) · [Partial scenario summary](../../artifacts/duration_studies/2026-12-06-d4e45790af494c5b8cad92851105a4e2/integrity_audit/scenario_summary.csv)

## Decision before further training

Stages B and C, secondary experiments and the final 100% load evaluation remain pending. The interrupted matrix cannot support a duration recommendation or a comparison across surrogates. Preserve these artifacts as execution diagnostics.

Check the acquisition records for the two Plate scenarios. If independent corrected measurements are available, version the corrected inputs and repeat the overlap audit. If the supplied traces are the intended inputs, a revised four-fold design can place Plate 50% and 75% in the same validation fold. Keep the shared-inlet pair together too if its provenance warrants it. Verify the three development loads per fold, nine training and three validation scenarios, group separation, and held-out exclusion before approving the revised manifest. Changed scenario memberships or source data require recomputing affected fits, training parameters, rules and agents. Keep the original archive and manifests intact.
