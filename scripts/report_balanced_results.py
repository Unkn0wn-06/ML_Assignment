"""Build the preliminary report from completed checkpoints, without retraining."""

import argparse
import json
from pathlib import Path

import pandas as pd
from validate_cooling_actions import markdown

from data_centre_rl.scenario_splits import COMBINATIONS, FOUR_FOLDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    folder = args.run
    spec = json.loads((folder / "manifest.json").read_text())
    if set(spec["folds"]) != set(FOUR_FOLDS):
        parser.error("Supply a completed four-fold pilot directory")
    bench = pd.read_csv(folder / "benchmark.csv")
    score = pd.read_csv(folder / "scenario_results.csv")
    times = pd.read_csv(folder / "timings.csv")
    if len(times) != len(spec["controllers"]) * len(spec["seeds"]) * 4:
        parser.error("Incomplete four-fold results")
    exposure = pd.read_csv(folder / "exposure.csv")
    trained = exposure[exposure.steps > 0]
    per_seed = score.groupby(["controller", "seed"])[
        ["mean_p_dc", "any_violation", "violating_step_share"]
    ].mean()
    seed_spread = per_seed.groupby(level=0).std()
    result = bench.set_index("controller")[
        [
            "mean_p_dc",
            "power_saving_percent",
            "any_violation",
            "violating_step_share",
            "paired_kw",
            "benchmark_met",
        ]
    ].copy()
    result["power_seed_sd"] = seed_spread.mean_p_dc
    result["any_violation"] = 100 * result.any_violation
    result["violating_step_share"] = 100 * result.violating_step_share
    result["episodes_seed_sd_pp"] = 100 * seed_spread.any_violation
    result["steps_seed_sd_pp"] = 100 * seed_spread.violating_step_share
    algos = ["Q-Learning", "SARSA", "DQN", "PPO"]
    selected = result.loc[algos]
    winners = selected.index[selected.benchmark_met].tolist()
    budgets = spec["config"]["budgets"]
    costs = []
    estimated_bytes = 0
    for name in algos:
        rows = times[times.controller == name]
        target = (
            budgets["full"]["tabular_episodes"] * spec["config"]["horizon"]
            if name in algos[:2]
            else budgets["full"]["deep_timesteps"]
        )
        train_secs = rows.seconds.sum() / rows.interactions.sum() * target
        projected = 120 * (train_secs + (rows.run_seconds - rows.seconds).mean())
        shard_bytes = sum(p.stat().st_size for p in folder.glob("*-" + name + ".json"))
        estimated_bytes += 120 * shard_bytes / len(rows) * target / rows.interactions.mean()
        costs.append(
            {
                "Algorithm": name,
                "Pilot runs": len(rows),
                "Interactions/run": rows.interactions.mean(),
                "Training s/run": rows.seconds.mean(),
                "Full interactions/run": target,
                "Projected hours (120 runs)": projected / 3600,
            }
        )
    overhead = (
        24 * times.groupby("experiment").fit_seconds.first().mean()
        + 120 * times[~times.controller.isin(algos)].groupby("controller").run_seconds.mean().sum()
    )
    hours = sum(x["Projected hours (120 runs)"] for x in costs) + overhead / 3600
    disk = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
    shard_total = sum(p.stat().st_size for p in folder.glob("MB-*.json"))
    estimated_mb = estimated_bytes * disk / shard_total / 1e6
    allocations = pd.DataFrame(
        [
            {
                "ID": key,
                "Initial fold": FOUR_FOLDS.index(key) + 1 if key in FOUR_FOLDS else "—",
                **{s.split("Test_")[0]: s.split("_")[1].replace("percent", "%") for s in test},
            }
            for key, test in COMBINATIONS.items()
        ]
    )
    folds = (
        score.groupby(["experiment", "controller"])[
            ["mean_p_dc", "any_violation", "violating_step_share"]
        ]
        .mean()
        .reset_index()
    )
    folds[["any_violation", "violating_step_share"]] *= 100
    counts = (
        trained.groupby("controller")
        .agg(
            min_episodes=("episodes", "min"),
            max_episodes=("episodes", "max"),
            min_steps=("steps", "min"),
            max_steps=("steps", "max"),
        )
        .reset_index()
    )
    report = [
        "# Mixed balanced scenario evaluation",
        "## Scope",
        "Verified 16 files × 720 observations = 11,520 rows, uniformly two minutes apart within each scenario. Each experiment trains on 8,640 rows and tests on 2,880. No adjacent rows from one scenario cross the outer split.",
        "## Scenario allocations",
        "Cells give test loads. Each remaining cell in that configuration goes to training. Across all 24 experiments each scenario appears in testing six times and training eighteen times. The four numbered folds test each scenario once.",
        markdown(allocations),
        "## Preliminary results",
        f"Reference model: {spec['variant']}. Seeds: {spec['seeds']}. All four agents trained independently per split and seed. The pilot budget was {budgets['pilot']['tabular_episodes']} episodes or {budgets['pilot']['deep_timesteps']} deep-agent steps. Three matched evaluation starts per scenario, 50-step horizon and 29 °C limit. Earlier AAU experiments influenced the design; these are internal generalisation results.",
        "Power and safety average scenarios equally. Any violation is percent of episodes; violating-step share pools steps within each scenario and seed before averaging. Seed SD is descriptive sample standard deviation. Paired kW uses equal-duration full-horizon episodes. Positive savings favour the candidate. The joint benchmark requires ≥1% lower scenario-balanced mean power and no increase in either safety measure.",
        markdown(result.reset_index()),
        "Controllers meeting the joint benchmark: " + (", ".join(winners) or "none") + ".",
        "## Results by fold",
        "Safety columns are percentages.",
        markdown(folds),
        "## Training exposure",
        "Minimum and maximum over training scenarios, folds and seeds. Episode counts can differ by one for incomplete shuffled cycles; step counts also reflect episode length. Infeasible scenarios and actual starts are identified in exposure.csv (eligible start counts) and timings.csv (missing test scenarios).",
        markdown(counts),
        f"Training scenario records with zero eligible starts: {(exposure.eligible_starts == 0).sum()}. Missing evaluation scenario entries: {times.test_infeasible.notna().sum()}. Matched full-horizon episode pairs per controller: {score.groupby('controller').pairs.sum().to_dict()}.",
        "## Computational estimate",
        markdown(pd.DataFrame(costs)),
        f"Measured pilot outputs: {disk / 1e6:.1f} MB. Projected serial total for one reference surrogate: approximately **{hours:.2f} hours** and **{estimated_mb:.0f} MB** of local outputs. This is a budget projection from this CPU run including model fitting and evaluation, not a full-scale timing. Deep-network warm-up, simulator speed, hardware and early stopping can change it. Three surrogates would require 1,440 agent runs; benchmark the other two before scheduling them.",
        "## Interpretation",
        "The 24 splits reuse the same 16 underlying scenarios; seeds repeat scenarios and initial conditions. The effective evidence is not 480 independent datasets. Descriptive summaries include mean, standard deviation, median and both extremes. Compare controllers within matched scenario, seed and start. Report durations and equivalent-service paired power alongside energy. Training-curve first/last quarters are descriptive and do not prove convergence.",
        "The transition model uses supply as a proxy for unlogged actions. See [Cooling action validation](COOLING_ACTION_REPORT.md) for delayed responses, power sign reversals and forecast error. A numerical power saving in this simulator is not a verified facility energy saving.",
        "## Progress checklist",
        "- [x] Verify inventory, all 24 allocations and disjoint four-fold coverage.\n- [x] Select simulator size on a chronological inner split; validate three simulators across four outer folds.\n- [x] Run a small four-algorithm integration and a two-seed four-fold pilot with both baseline controllers.\n- [x] Export matched outcomes, training durations, exposure, learning histories and grouped statistics.\n- [ ] Obtain approval for the 24-combination, five-seed experiment.\n- [ ] Perform external validation as a separate project.",
    ]
    Path("docs/validation/BALANCED_SCENARIO_REPORT.md").write_text(
        "\n\n".join(report) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
