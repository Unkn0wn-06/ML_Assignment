# Training duration optimisation — Phase 1 inspection

**6 December 2026 · Branch `feature/mixed-balanced-scenario-training` · Commit `4d6a101`**

Q-Learning and SARSA already accept configurable episode counts and use proportional epsilon decay. Two gaps matter before extending training. Duration selection needs a validation split confined to the 25%–75% loads, and training history needs enough detail to show whether extra episodes improve coverage, thermal safety or policy stability.

The working tree was clean at the end of the inspection. All **36 existing tests passed in 73.50 seconds**, with one Windows CPU-detection warning. The inspection ran no extended training experiments and made no code changes.

## 1. Project architecture and existing evidence

The AAU loader found **11,520 observations across 16 scenarios**, covering four containment configurations and four IT loads. The 12 scenarios at 25%, 50% and 75% load contain 8,640 observations. Preprocessing orders measurements by time and constructs next-step targets within each scenario. [Dataset loader](../../src/data_centre_rl/data.py)

The levels forest predicts absolute thermal and electrical outcomes. The deltas forest predicts changes in outlet and return temperature and absolute electrical outcomes. The boosting variant imposes a monotonic supply-temperature constraint on its two temperature predictions. The Gymnasium environment uses these surrogates during rollouts. The project includes Q-Learning, SARSA, stateless threshold control, stateful hysteresis control, the Streamlit dashboard, saved experiments and a local Three.js replay. AAU records observations without explicit actuator commands, so a change in simulated facility power measures the response to the bounded supply-temperature proxy. Real-world savings would require independent validation. [Surrogates](../../src/data_centre_rl/transition_model.py) · [Environment](../../src/data_centre_rl/environment.py) · [Controllers](../../src/data_centre_rl/baselines.py) · [Dashboard](../../app.py)

The historical 300-episode comparison used 50 estimators, simulator seed 42, agent seeds 42–44 and a 50-step horizon. The following levels-forest results used the refined termination rule and safety encoder. The four 100% load scenarios were already examined in that study. [Original held-out results](../ui/REPORT.md)

| Controller | Mean facility power (kW) | Episodes with violations | Violating steps | Switching rate |
|---|---:|---:|---:|---:|
| Rule-based without hysteresis | 2.081 | 13.89% | 0.56% | 1.08% |
| Rule-based with hysteresis | 2.085 | 13.89% | 0.56% | 0.34% |
| Q-Learning | 2.086 | 25.00% | 5.11% | 41.84% |
| SARSA | 2.082 | 22.22% | 4.72% | 40.87% |

Neither learned controller met the joint benchmark. These results provide a baseline for investigating duration. They do not show whether additional training will help.

## 2. Actual and intended configuration

| Setting | Verified implementation | Intended setting and recommended action |
|---|---|---|
| Training episodes | The trainer accepts an integer. The dashboard defaults to 300 and caps at 1,000. The standalone CLI accepts `--episodes`. Balanced presets use 12, 36 or 300. The historical comparison fixes 300. | Set explicit budgets of 300, 500, 1,000, 2,000 and 5,000. Keep 10,000 optional. |
| Episode horizon | The dashboard, balanced runner and historical comparison use 50. The standalone CLI and base configuration default to 100. | Set **50 explicitly** for every duration run. |
| Learning rate and discount | Both agents use α = 0.10 and γ = 0.90. | Retain both. |
| Exploration | Epsilon falls linearly from 1.00 to 0.05 during the first 60% of the proposed budgets. At 300 episodes it reaches its minimum on episode 180 and stays there for episodes 181–300. Evaluation is greedy. | Retain the schedule. Test the first episode, the endpoint, the plateau and very small budgets. |
| Seeds and model size | The historical comparison uses agent seeds 42–44 and 50 estimators with simulator seed 42. Balanced runs can default to seed 42 alone or use 42–46, with a 30-tree budget. | Use agent seeds 42–44. Keep each fitted surrogate fixed across budgets within the same split. Use 50 estimators to reproduce the historical baseline. |
| Actions and supply limits | Actions 0, 1 and 2 change supply by +0.5, 0 and −0.5 °C respectively. Raising supply decreases cooling. The bounds are the training partition’s 1st and 99th percentiles, **14.1 and 25.3 °C** across the 12 development scenarios. | Retain the mapping and recompute bounds from the training scenarios of each inner fold. |
| Safety and reward | The limit is 29 °C. Serious termination occurs strictly above 30.5 °C. The penalty weights for facility power, PUE, quadratic outlet excess and switching are 1.0, 0.5, 10.0 and 0.05 respectively. | Retain refined mode and keep legacy termination off. |
| Early-termination cost | The training data determine the coefficient per remaining step. It is **5** on the full development partition and can differ on an inner fold. | Record the actual coefficient in each fold. Preserve the current reward rule. |
| Encoder | Six thermal-margin bins × three outlet-trend bins × three normalised supply-position bins × three previous actions gives **162 states and 486 state-action pairs**. | Retain the safety encoder. Track the shares of pairs visited and trusted separately. |
| Greedy policy safeguards | An action needs 10 visits in the current state to qualify. With no eligible action the policy maintains cooling. It prefers a trusted maintain action when its value is close to the best eligible value. | Measure fallback frequency and resulting temperatures. Maintaining the setpoint can still allow a violation. |

[Base configuration](../../configs/base.json) · [Balanced budgets](../../configs/balanced_experiments.json) · [Training and exploration](../../src/data_centre_rl/training.py) · [Encoder and policy updates](../../src/data_centre_rl/tabular.py)

## 3. Experimental validity and implementation gaps

1. **Selecting duration on unseen scenarios.** The standalone runner fits on every scenario supplied to it. The balanced runner expects all 16 scenarios and can include 100% loads in training. The historical comparison holds out 100% but evaluates those scenarios directly. Choosing a duration from repeated historical comparisons would use the final evaluation data for tuning. The saved 300-episode MB-01 checkpoint also belongs to a different split. [Standalone runner](../../scripts/train.py) · [Balanced runner](../../scripts/run_balanced_experiments.py) · [Historical comparison](../../scripts/verify_variants.py)
2. **Interpreting learning history.** The trainer’s `reward` history is average reward per executed step. It maintains visit counts internally and reports some end-of-run summaries. Episode-level power, safety, coverage, switching, epsilon and policy changes are missing from the saved learning curve. Dashboard smoothing uses ten observations. Extending training to 5,000 episodes also extends declining exploration to 3,000 episodes. A separate fixed-180-episode decay control could distinguish longer exploration from additional low-epsilon training. [Trainer](../../src/data_centre_rl/training.py) · [Charts](../../ui/charts.py)
3. **Interpreting the terminal penalty.** Mild violations incur quadratic penalties and the episode continues. For a serious exit with ten steps left, the full development partition gives an immediate extra cost of 50, in addition to the violation cost. At γ = 0.90, ten future safe steps costing 3.25 each have discounted cost of about 19.05 at the current decision. The penalty discourages an exit in that example. Future thermal costs can be larger. The existing synthetic test checks undiscounted returns. Add a discounted regression test before making a broader claim about reward hacking. [Termination tests](../../tests/test_termination.py)
4. **Matched service and safety.** Safe-start filtering can exclude a scenario with no eligible start. Early exits can reduce apparent power by shortening service. Record eligible starts, excluded scenarios, executed steps and completion rate. Compute both safety measures across all evaluated episodes and report full-horizon power comparisons using matched scenario, seed, episode and start row. The benchmark requires **at least 1% lower mean facility power than stateful hysteresis, with no increase in either episode violation rate or violating-step percentage**. [Evaluation](../../src/data_centre_rl/evaluation.py) · [Experiment orchestration](../../src/data_centre_rl/experiments.py)

## 4. Proposed implementation after review

| Phase | Files or components | Proposed work and reason |
|---|---|---|
| 2. Duration configuration | `training.py`, dedicated duration-study configuration and schedule tests | Expose the existing epsilon calculation as a testable function. Validate bounds and preserve defaults. The underlying trainer already accepts 5,000 episodes. |
| 3. History | `training.py` and `experiments.py` | Preserve existing chart columns. Add episode return, per-step reward, physical metrics, safety, duration, switching, epsilon, coverage and elapsed training time. Track policy decisions on a fixed set of development states. Provide 50- and 100-episode moving averages. |
| 4–5. Runner and evaluation | `scenario_splits.py`, a dedicated runner and existing evaluation and storage helpers | Reserve all four 100% scenarios. Divide the 12 development scenarios into four validation folds with one scenario per development load in each fold and nine training scenarios. Fit preprocessing and one surrogate per fold and variant. Train each agent and budget independently. Save settings, Q-tables, histories, timings and matched outcomes. |
| 6–7. Plots and selection | A plotting script consuming saved CSVs | Plot power, both safety measures, coverage, switching, reward, policy stability and runtime. Select duration on development results, freeze the choice, then evaluate on the previously examined 100% load scenarios. |

## 5. Estimated computation

The historical levels-forest pilot recorded approximately **0.164 ms of tabular training per executed step**. At that rate a 5,000-episode run reaching 50 steps every episode would take about **41 seconds of training**. The five proposed budgets, two algorithms, three variants and three seeds give 90 independent runs and at most 7.92 million training steps **per split**. Applying the pilot rate gives about **22 minutes per split**, or **87 minutes for four inner folds**.

These estimates exclude fitting, evaluation, plotting and logging. The timing came from a 30-tree levels forest. Other model variants and tree budgets can have different costs. The simulator already uses a packed-tree predictor for individual steps. Reusing compatible fitted surrogates avoids repeated fitting. Measure a 10–20 episode smoke run through the actual pipeline before scheduling longer experiments.

## 6. Reproduce the inspection tests on Windows

Run in PowerShell. The temporary experiment library keeps test outputs separate from saved presentation runs.

```powershell
Set-Location "$env:USERPROFILE\.codex\.chatgpt-projects\g-p-6af1e218cc308191b42294387c71a9aa\ML_Assignment-balanced"
$env:PYTHONPATH = (Resolve-Path .\src).Path
$env:COOLING_RL_LIBRARY = Join-Path $env:TEMP ("cooling-tests-" + [guid]::NewGuid())
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m pytest -q -p no:cacheprovider
```

**Decision requested after Phase 1:** review the findings and approve Phase 2 if the proposed duration configuration and schedule tests fit the study. Approval for the full training matrix is a separate decision.
