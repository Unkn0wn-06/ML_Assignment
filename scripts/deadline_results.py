"""Summarise frozen development and final results and time policy-only inference."""

import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import joblib
import pandas as pd
import torch
from deadline_compare import ROOT, compare, read
from stable_baselines3 import DQN, PPO

from data_centre_rl.baselines import FixedPolicy, RuleBasedPolicy, ThresholdPolicy
from data_centre_rl.data import STATE_COLUMNS
from data_centre_rl.training import model_action


def latency():
    torch.set_num_threads(1)
    obs = (
        pd.read_csv("artifacts/phase_6b_2r/1796625774961/observed.csv")[STATE_COLUMNS]
        .iloc[::50]
        .to_numpy("float32")
    )
    records = []
    for meta in sorted((ROOT / "final").rglob("complete.json")):
        r = read(meta)
        name = r["controller"]
        if name in ("PPO", "DQN"):
            agent = (PPO if name == "PPO" else DQN).load(meta.parent / "agent.zip", device="cpu")

            def act(obs, agent=agent):
                return model_action(agent, obs)
        else:
            if name in ("Q-Learning", "SARSA"):
                agent = joblib.load(meta.parent / "agent.joblib")
            else:
                agent = {
                    "Fixed setpoint": FixedPolicy,
                    "Rule-based": RuleBasedPolicy,
                    "Rule-based (no hysteresis)": ThresholdPolicy,
                }[name]()
            act = agent.predict
        act(obs[0])
        tic = perf_counter_ns()
        for sample in obs:
            act(sample)
        records.append(
            {
                "controller": name,
                "seed": r["seed"],
                "us_per_call": (perf_counter_ns() - tic) / len(obs) / 1000,
                "observations": len(obs),
            }
        )
    df = pd.DataFrame(records)
    df.to_csv(ROOT / "inference.csv", index=False)
    return df.groupby("controller").us_per_call.mean()


def matrix(df):
    a = df.reset_index()

    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    return "\n".join(
        ["| " + " | ".join(a.columns) + " |", "|" + "---|" * len(a.columns)]
        + ["| " + " | ".join(map(cell, r)) + " |" for r in a.itertuples(index=False, name=None)]
    )


def main():
    (ROOT / "software.json").write_text(
        json.dumps(
            {
                package: version(package)
                for package in (
                    "stable-baselines3",
                    "torch",
                    "gymnasium",
                    "scikit-learn",
                    "numpy",
                    "pandas",
                    "streamlit",
                )
            },
            indent=2,
        )
    )
    for stage in ("development", "final"):
        compare(stage)
    us = latency()
    text = [
        "# Deadline completion results",
        "## Execution",
        "All seven controllers were evaluated against the hysteresis reference on matched starts. Historical V2 records supplied 24 tabular runs and 24 rule controls after checksum and configuration verification. The new development runs covered 12 DQN, 12 PPO and 12 fixed-target evaluations. Selection included all seven for coverage and was frozen before opening the four full-load files. An aligned-trace audit found no identical development/final measurement channels across partitions. Historical project documentation had already reported full-load results, so the final split is not a prospectively unseen external dataset.",
        "The fixed policy uses a global 20 °C target and approaches the closest reachable setting in 0.5 °C steps. Before this study it held the episode's initial setting. Old pickled fixed policies retain that behavior. The 29 °C limit, refined termination, original reward, safe starts, 50-step horizon and seeds 42–44 apply throughout. The RF levels simulator uses 50 trees and seed 42. Its use is confined to comparative simulation. At final evaluation 100% load exceeds the largest development load (75%); absolute outcomes and counterfactual savings are extrapolations.",
        "## Compute and verification",
        "DQN used a 0.001 learning rate, batch 64, buffer 20,000, learning starts at 500 and target interval 250. PPO used 0.0003, rollout 256 and minibatch 64. Other settings follow the installed Stable-Baselines3 defaults. Requested transitions per main fit were 50,000. DQN completed 50,000, PPO completed 50,176 due to rollout batching. Both smoke tests used 1,024 steps, performed optimizer updates, reloaded checkpoints and evaluated from matched starts. Per-run counters include episodes that executed at least one step. Neural policies use deterministic inference.",
        "All 76 tests passed, with one Windows core-discovery warning. See [test log](artifacts/deadline/test.log). [Phase 6B.2R](docs/validation/TRAINING_DURATION_PHASE_6B_2R.md) documents the diagnostic suite, measurements, support limits and reproduction commands.",
    ]
    for stage in ("development", "final"):
        folder = ROOT / "results" / stage
        s = pd.read_csv(folder / "summary.csv").set_index("controller")
        r = pd.read_csv(folder / "runs.csv")
        ep = pd.read_csv(folder / "episodes.csv")
        base = ep[ep.controller == "Rule-based"]
        unique_starts = len(base.drop_duplicates(["fold", "scenario", "start_row"]))
        neural = r[r.controller.isin(["PPO", "DQN"])]
        leader = s.power_saving_pct.idxmax()
        decision = (
            f"{leader} had the largest mean simulated saving ({s.loc[leader, 'power_saving_pct']:.2f}%). "
            f"{int(s.passing_runs.sum())} controller/fold/seed comparisons met the full benchmark. "
            f"Steps above 29 °C for {leader}: {s.loc[leader, 'pooled_violating_step_pct']:.2f}%, "
            f"versus {s.loc['Rule-based', 'pooled_violating_step_pct']:.2f}% for hysteresis."
        )
        text.extend(
            [
                "## " + stage.capitalize(),
                decision,
                f"The hysteresis reference has {len(base)} episode records and {unique_starts} distinct fold/scenario/start rows. Adjacent seeds deliberately reuse some starts under the historical protocol. Fold and seed summaries describe variability and do not constitute independent replications.",
                f"{len(r)} controller/fold/seed records, {len(ep)} evaluated episodes. Total neural training time {neural.training_seconds.sum() / 60:.1f} minutes, {int(neural.transitions.sum()):,} transitions and {int(neural.optimizer_updates.sum()):,} optimizer updates. Times include machine contention. The pass count applies the ≥1% power criterion with non-worsening episode and pooled step violations, serious terminations and completion. Percent savings are episode-weighted within a run and equally weighted across runs.",
                matrix(
                    s[
                        [
                            "mean_power_kw",
                            "power_saving_pct",
                            "mean_pue",
                            "max_outlet_c",
                            "pooled_violating_step_pct",
                            "completion_pct",
                            "passing_runs",
                            "runs",
                        ]
                    ]
                ),
                matrix(
                    s[
                        [
                            "mean_outlet_c",
                            "episode_violation_pct",
                            "switching_rate",
                            "reward_per_step",
                            "training_seconds",
                            "evaluation_seconds",
                        ]
                    ]
                ),
                f"![Simulated {stage} savings]({folder.as_posix()}/power.png)",
                f"[Per-run metrics and counters]({folder.as_posix()}/runs.csv) · [Per-fold means]({folder.as_posix()}/fold.csv) · [Per-seed means]({folder.as_posix()}/seed.csv) · [Episode records and start rows]({folder.as_posix()}/episodes.csv).",
            ]
        )
    text.extend(
        [
            "## Inference and evidence",
            "Mean CPU policy-only time in microseconds per observation on the same 173 development observations, one warm-up per policy and three final seeds. Evaluation seconds above also include environment transitions, aggregation and replay recording.",
            matrix(us.to_frame()),
            "[Run manifest and frozen rationale](artifacts/deadline/final_freeze.json) · [Final split audit](artifacts/deadline/final_integrity.json) · [Historical checkpoint IDs](artifacts/deadline/verified_history.csv) · [Development checkpoints](artifacts/deadline/development) · [Final checkpoints](artifacts/deadline/final).",
            "The live dashboard was checked in headless Edge. [Development screenshot](artifacts/deadline/dashboard_development.png) · [Final screenshot](artifacts/deadline/dashboard_final.png) · [Regression tests](artifacts/deadline/final_tests.log) · [Ruff](artifacts/deadline/ruff.log) · [Whitespace check](artifacts/deadline/whitespace.log).",
            "## Run and reproduce",
            "From the balanced checkout, use PowerShell. Completed runs are verified and reused. Opening the dashboard starts no training. Under Compare, expand Verified controller comparison and select the partition.",
            "```powershell\n$env:PYTHONPATH = (Resolve-Path .\\src).Path\npython scripts/deadline_run.py smoke\npython scripts/deadline_run.py development\npython scripts/deadline_run.py final\npython scripts/deadline_results.py\npython -m pytest -q\npython -m ruff check .\ngit diff --check\npython -m streamlit run app.py\n```",
        ]
    )
    Path("DEADLINE_COMPLETION_RESULTS.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
