# Phase 6B.1 — Learning-rate comparison

## Decision

Keep alpha 0.10 as the Q-Learning reference for the power-and-safety objective. At 0.05, mean saving fell from 1.005% to 0.861% and action switching fell by 9.429 percentage points. SARSA saving changed by only −0.003 percentage points while switching fell by 6.311 points. Trusted coverage changed by under 0.13 points in either algorithm. Both rates qualified in folds 1 and 3 for each algorithm; neither qualified in folds 2 or 4. No candidate meets the all-four-fold selection rule.

Preserve the 0.05 results as evidence of a switching trade-off. Before approving a wider search, inspect the existing matched trajectories on fold 4, especially PlateTest at 25%: Q-Learning used more power than hysteresis there at both rates, and SARSA also recorded violations. The existing 1,000-episode monotone-surrogate controls at alpha 0.10 yielded only 0.193% saving for Q-Learning and 0.141% for SARSA, both with full completion and zero observed violations. This sensitivity to the surrogate limits extrapolation of the levels-forest savings. [Phase 5 surrogate comparison](TRAINING_DURATION_PHASE_5_V2_RESULTS.md)

The final resume check verified all 24 new agents and 24 shared rules with zero pending settings. The 24 alpha 0.10 control agents were verified separately. [Final candidate verification manifest](../../artifacts/duration_studies/2026-12-07-3c0e11ee33be4205a3161217ee62d691/manifest.json)

## Design and verification

Twenty-four independent agents used learning rate 0.05. Their 24 matched learning-rate 0.10 controls and 24 matched rule evaluations (stateful hysteresis and stateless threshold) were reused from the verified Phase 5/6A library. Each agent trained for 1,000 episodes on the levels random forest with 50 estimators and surrogate seed 42. Agent seeds were 42–44. Epsilon fell from 1.00 to 0.05 over 600 episodes. The discount was 0.90 and the horizon 50 steps.

The four Duration-V2 folds each used nine training and three development validation scenarios. Both designated groups stayed together. The preflight compared 66 development pairs and found zero cross-partition thermal conflicts. Training data supplied preprocessing, surrogate fit, supply bounds, terminal penalty, initialization and policy probes. The existing action map, visit safeguards, safety encoder, reward, 29 °C outlet limit and serious termination strictly above 30.5 °C were retained. All 100% scenarios remained reserved.

Before execution, paired manifest specifications matched field by field after substituting alpha and the resulting identity. Baseline identities matched exactly. Post-run verification checked the learning rate recorded from each trained agent, gamma, visit threshold, all 1,000 recorded epsilon values, training/validation fingerprints and nine identical scenario/seed/episode/start-row/horizon combinations across each matched group. All 75 automated tests passed in 46.93 seconds with one Windows physical-core detection warning. Ruff and Git whitespace checks passed.

Four concurrent fold invocations produced six new agents per fold, with zero failed settings. Each fold fitted one surrogate and reused six rule records. The four invocations took 2.48 minutes wall clock including startup, checks and summary export. New artifacts occupied 41.5 MiB. Training accumulated 8.65 worker minutes; evaluation took 6.5 worker seconds. Preparation for the four fits took 8.6 worker seconds. The default configuration and historical artifacts were preserved; the isolated study configuration changes one value.

## Validation and training results

Configuration means give equal weight to the 12 fold/seed settings. Positive savings indicate lower simulated facility power than the matched rule. The pooled violation rate weights executed steps within each run. Episode violation rate counts episodes with any outlet temperature above 29 °C. The benchmark requires at least 1% saving against hysteresis with no increase in either safety rate.

| Agent | Alpha | kW | Saving vs hysteresis % | Saving vs stateless % | Violating episodes % | Pooled steps % | Full saving % | Completion % | Pass / 12 | Folds / 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Q-Learning | 0.05 | 1.955 | 0.861 | 0.628 | 0.000 | 0.000 | 0.861 | 100.000 | 5 | 2 |
| Q-Learning | 0.1 | 1.952 | 1.005 | 0.773 | 0.000 | 0.000 | 1.005 | 100.000 | 6 | 2 |
| SARSA | 0.05 | 1.957 | 0.786 | 0.554 | 0.926 | 0.019 | 0.786 | 100.000 | 6 | 2 |
| SARSA | 0.1 | 1.957 | 0.790 | 0.557 | 0.926 | 0.019 | 0.790 | 100.000 | 6 | 2 |

| Agent | Alpha | Switching % | Visited pairs % | Trusted pairs % | Probe fallback % | Policy change % | Validation reward/step | Final 100 training episodes reward/step |
|---|---|---|---|---|---|---|---|---|
| Q-Learning | 0.05 | 15.401 | 92.678 | 76.766 | 18.277 | 21.938 | -3.205 | -3.271 |
| Q-Learning | 0.1 | 24.830 | 92.455 | 76.698 | 18.210 | 25.404 | -3.209 | -3.271 |
| SARSA | 0.05 | 23.432 | 92.455 | 76.612 | 18.613 | 21.967 | -3.210 | -3.271 |
| SARSA | 0.1 | 29.743 | 92.747 | 76.492 | 18.677 | 24.723 | -3.213 | -3.271 |

The new arm evaluated 216 episodes, with 0 early thermal terminations and 0 data-end truncations. There were 216 matched full-horizon comparisons. Visited/trusted coverage and probe measures describe training; switching describes actions during validation.

## Paired effects and fold consistency

Changes below subtract the 0.10 result from the 0.05 result at the same fold and seed. Percentage-point SDs describe variation across four seed-averaged folds and three fold-averaged seeds. These are descriptive spreads across overlapping partitions and reused starts.

| Agent | Saving Δ pp | Fold SD | Seed SD | Violating episodes Δ pp | Pooled steps Δ pp | Switching Δ pp | Trusted coverage Δ pp | Fallback Δ pp |
|---|---|---|---|---|---|---|---|---|
| Q-Learning | -0.144 | 0.377 | 0.129 | 0.000 | 0.000 | -9.429 | 0.069 | 0.067 |
| SARSA | -0.003 | 0.091 | 0.100 | 0.000 | 0.000 | -6.311 | 0.120 | -0.064 |

Each fold averages three paired seeds. Qualification requires unchanged or better completion, no increase in either thermal measure, and at least 1% saving for both all starts and full-horizon pairs, relative to hysteresis. The same thresholds apply to both alphas.

| Agent | Fold | 0.10 saving % | 0.05 saving % | 0.05 episode violation Δ vs rule (pp) | 0.05 pooled steps Δ vs rule (pp) | 0.10 qualifies | 0.05 qualifies |
|---|---|---|---|---|---|---|---|
| Q-Learning | Duration-V2-1 | 2.127 | 1.823 | 0.000 | 0.000 | True | True |
| Q-Learning | Duration-V2-2 | 0.391 | 0.509 | 0.000 | 0.000 | False | False |
| Q-Learning | Duration-V2-3 | 2.237 | 1.638 | 0.000 | 0.000 | True | True |
| Q-Learning | Duration-V2-4 | -0.734 | -0.526 | 0.000 | 0.000 | False | False |
| SARSA | Duration-V2-1 | 1.631 | 1.720 | 0.000 | 0.000 | True | True |
| SARSA | Duration-V2-2 | 0.436 | 0.322 | 0.000 | 0.000 | False | False |
| SARSA | Duration-V2-3 | 1.878 | 1.927 | 0.000 | 0.000 | True | True |
| SARSA | Duration-V2-4 | -0.786 | -0.823 | 3.704 | 0.074 | False | False |

PlateTest at 25% load was flagged in Phase 6A. Its seed-averaged scenario results were:

| Agent | Alpha | Saving % | Pooled violating steps % | Completion % |
|---|---|---|---|---|
| Q-Learning | 0.05 | -1.446 | 0.000 | 100.000 |
| Q-Learning | 0.1 | -1.587 | 0.000 | 100.000 |
| SARSA | 0.05 | -2.080 | 0.222 | 100.000 |
| SARSA | 0.1 | -1.771 | 0.222 | 100.000 |

## Figures and numerical evidence

![Power, thermal safety, coverage and switching by fold](../../artifacts/phase_6b_1/1796624755909/fold_comparison.png)

![Paired change in power savings by seed and fold](../../artifacts/phase_6b_1/1796624755909/paired_savings.png)

[Configuration results](../../artifacts/phase_6b_1/1796624755909/configuration_summary.csv) · [24 paired agents](../../artifacts/phase_6b_1/1796624755909/paired_runs.csv) · [72 paired scenarios](../../artifacts/phase_6b_1/1796624755909/paired_scenarios.csv) · [Fold-level qualification](../../artifacts/phase_6b_1/1796624755909/fold_summary.csv) · [Seed means](../../artifacts/phase_6b_1/1796624755909/paired_seed_means.csv) · [Matched rules](../../artifacts/phase_6b_1/1796624755909/rule_controls.csv) · [Runtime and storage](../../artifacts/phase_6b_1/1796624755909/runtime.csv) · [Executed fold directories](../../artifacts/phase_6b_1/1796624755909/jobs.json) · [Candidate configuration](../../artifacts/phase_6b_1/1796624755909/alpha_005.json)

[Control verification](../../artifacts/duration_studies/2026-12-07-521f9ff10c67436b91ba69c75f88d652/manifest.json) · [Candidate dry run](../../artifacts/duration_studies/2026-12-07-c5c8e2bcbba04c41b61a85d35fd382c1/manifest.json) · [Integrity audit](../../artifacts/duration_studies/2026-12-07-c5c8e2bcbba04c41b61a85d35fd382c1/integrity.json)

## Reproduction

From the balanced checkout, the commands below reproduce the two dry runs and the execution arguments. The original execution used four concurrent folds. Resume reuses compatible artifacts.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest -q
python -m ruff check .
git diff --check
$opts = @('--variants','levels','--budgets','1000','--schedules','proportional','--resume')
python scripts/run_training_duration.py @opts --dry-run
$cfg = 'artifacts/phase_6b_1/1796624755909/alpha_005.json'
python scripts/run_training_duration.py @opts --config $cfg --dry-run
foreach ($i in 1..4) {
  python -u scripts/run_training_duration.py @opts --config $cfg --folds "Duration-V2-$i" --execute
}
```

These experiments measure responses in an observational surrogate. Three seeds and repeated use of grouped development folds limit generalisation. An individual run passing the benchmark or a stable probe score does not establish a deployable policy or mathematical convergence.
