"""Run or resume independently trained controllers. Default is a single-fold smoke test."""

import argparse
import hashlib
import json
import tempfile
import uuid
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from data_centre_rl import experiment_store as store
from data_centre_rl.data import load_csv_directory
from data_centre_rl.experiments import CONTROLLERS, prepare_experiment, run_controller
from data_centre_rl.scenario_splits import COMBINATIONS, FOUR_FOLDS, allocation
from data_centre_rl.transition_model import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTROLLERS = ["Rule-based", "Fixed setpoint", "Q-Learning", "SARSA", "DQN", "PPO"]
BASE_KEYS = ["experiment", "variant", "seed", "scenario"]
METRICS = [
    "mean_p_dc",
    "energy_kwh",
    "mean_pue",
    "mean_cop",
    "mean_outlet_temperature",
    "max_outlet_temperature",
    "any_violation",
    "violating_step_share",
    "violation_degree_steps",
    "survival_fraction",
    "early_termination",
    "total_reward",
    "return_per_step",
    "switching_rate",
    "paired_kw",
    "paired_percent",
]


def records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def collect(run, ctx, interval):
    metrics = run.scenario_metrics.copy()
    tested = set(metrics.get("scenario", []))
    absent = sorted(ctx.held_out_scenarios - tested)
    if not metrics.empty:
        metrics["energy_kwh"] = metrics.mean_p_dc * metrics.steps * interval / 60
        metrics["early_termination"] = (metrics.end_reason == "violation") & (
            metrics.steps < metrics.horizon
        )
        meta = ctx.evaluation_data.groupby("scenario")[["configuration", "load_fraction"]].first()
        metrics = metrics.join(meta, on="scenario")
        counts = (
            run.trajectories.groupby(["scenario", "episode", "action"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=[0, 1, 2], fill_value=0)
        )
        metrics = metrics.join(
            counts.set_axis(["decrease_steps", "maintain_steps", "increase_steps"], axis=1),
            on=["scenario", "episode"],
        )
    return {
        "episodes": records(metrics),
        "exposure": records(run.exposure),
        "learning": records(run.learning_curve),
        "training_seconds": run.training_seconds,
        "test_infeasible": absent,
    }


def write_checkpoint(path, result):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(result, handle, allow_nan=False)
    Path(handle.name).replace(path)


def export(results, out):
    frames = {name: [] for name in ["episodes", "exposure", "learning"]}
    timings = []
    for result in results:
        keys = result["identity"]
        for field, items in frames.items():
            if result[field]:
                items.append(pd.DataFrame(result[field]).assign(**keys))
        timings.append(
            {
                **keys,
                "fit_seconds": result["fit_seconds"],
                "selected_trees": result["selected_trees"],
                "seconds": result["training_seconds"],
                "run_seconds": result["run_seconds"],
                "interactions": sum(x["steps"] for x in result["exposure"]),
                "test_infeasible": ",".join(result["test_infeasible"]),
            }
        )
    for k, v in frames.items():
        frames[k] = pd.concat(v, ignore_index=True) if v else pd.DataFrame()
        frames[k].to_csv(out / (k + ".csv"), index=False)
    curve = frames["learning"]
    if not curve.empty:
        trends = []
        for key, path in curve.groupby(["variant", "experiment", "controller", "seed"]):
            window = max(1, len(path) // 4)
            trends.append(
                dict(zip(["variant", "experiment", "controller", "seed"], key, strict=True))
                | {
                    "first_quarter_reward": path.reward.iloc[:window].mean(),
                    "last_quarter_reward": path.reward.iloc[-window:].mean(),
                    "observations": len(path),
                }
            )
        pd.DataFrame(trends).to_csv(out / "learning_trends.csv", index=False)
    timings = pd.DataFrame(timings)
    timings.to_csv(out / "timings.csv", index=False)
    exposure = frames["exposure"]
    for dimension in ["configuration", "load_fraction"]:
        exposure.groupby(["variant", "experiment", "controller", "seed", dimension])[
            ["episodes", "steps"]
        ].sum().to_csv(out / ("exposure_by_" + dimension + ".csv"))
    eps = frames["episodes"]
    if eps.empty:
        return
    match = [*BASE_KEYS, "episode", "start_row", "steps", "horizon"]
    base = eps.loc[
        (eps.controller == "Rule-based") & (eps.steps == eps.horizon), match + ["mean_p_dc"]
    ]
    eps = eps.merge(
        base.rename(columns={"mean_p_dc": "baseline_kw"}),
        how="left",
        on=match,
        validate="many_to_one",
    )
    eps["paired_kw"] = eps.baseline_kw - eps.mean_p_dc
    eps["paired_percent"] = 100 * eps.paired_kw / eps.baseline_kw
    eps["pairs"] = eps.paired_kw.notna().astype(int)
    eps.to_csv(out / "episodes.csv", index=False)
    keys = [*BASE_KEYS, "controller", "configuration", "load_fraction"]
    scenario = eps.groupby(keys)[METRICS].mean()
    totals = eps.groupby(keys)[
        ["steps", "violation_count", "decrease_steps", "maintain_steps", "increase_steps"]
    ].sum()
    scenario["violating_step_share"] = totals.violation_count / totals.steps
    scenario["max_outlet_temperature"] = eps.groupby(keys).max_outlet_temperature.max()
    for name in ["decrease_steps", "maintain_steps", "increase_steps"]:
        scenario[name] = totals[name]
    scenario["pairs"] = eps.groupby(keys).pairs.sum()
    scenario = scenario.reset_index()
    scenario.to_csv(out / "scenario_results.csv", index=False)
    # Reduce repetitions of each underlying scenario before overall aggregation.
    for dims in [[], ["experiment"], ["seed"], ["configuration"], ["load_fraction"], ["scenario"]]:
        group = ["variant", "controller", *dims]
        units = (
            scenario.groupby(list(dict.fromkeys([*group, "scenario"])))[METRICS]
            .mean()
            .reset_index()
        )
        source = scenario if dims == ["scenario"] else units
        stats = source.groupby(group)[METRICS].agg(["mean", "std", "median", "min", "max"])
        stats.columns = ["_".join(c) for c in stats.columns]
        stats.to_csv(out / ("summary_" + ("_".join(dims) or "overall") + ".csv"))
    balanced = (
        scenario.groupby(["variant", "controller", "scenario"])[METRICS]
        .mean()
        .groupby(level=[0, 1])
        .mean()
        .reset_index()
    )
    baseline = balanced.loc[balanced.controller == "Rule-based"].set_index("variant")
    if not baseline.empty:
        for metric in ["any_violation", "violating_step_share", "mean_p_dc"]:
            balanced["baseline_" + metric] = balanced.variant.map(baseline[metric])
        balanced["power_saving_percent"] = 100 * (
            1 - balanced.mean_p_dc / balanced.baseline_mean_p_dc
        )
        balanced["benchmark_met"] = (
            (balanced.mean_p_dc <= 0.99 * balanced.baseline_mean_p_dc)
            & (balanced.any_violation <= balanced.baseline_any_violation)
            & (balanced.violating_step_share <= balanced.baseline_violating_step_share)
        )
    balanced.to_csv(out / "benchmark.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["single", "four", "all"], default="single")
    parser.add_argument("--combination", choices=COMBINATIONS, default=FOUR_FOLDS[0])
    parser.add_argument("--budget", choices=["smoke", "pilot", "full"], default="smoke")
    parser.add_argument("--variant", choices=["levels", "deltas", "monotone"], default="levels")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--controllers", choices=CONTROLLERS, nargs="+", default=DEFAULT_CONTROLLERS
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/AAU")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/balanced_experiments")
    parser.add_argument(
        "--launch-comprehensive",
        action="store_true",
        help="Explicit opt-in for an approved all-combination run",
    )
    parser.add_argument("--experiment-name")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "all" and not args.launch_comprehensive:
        parser.error("Comprehensive runs require explicit approval and --launch-comprehensive.")
    cfg = json.loads((ROOT / "configs/balanced_experiments.json").read_text())
    seeds = args.seeds or (cfg["seeds"] if args.mode == "all" else [42])
    folds = {"single": [args.combination], "four": FOUR_FOLDS, "all": list(COMBINATIONS)}[args.mode]
    variant = VARIANTS[["levels", "deltas", "monotone"].index(args.variant)]
    data = load_csv_directory(args.data_dir)
    timing = data.groupby("scenario").time.diff().dropna()
    interval = float(timing.iloc[0]) if timing.nunique() == 1 and timing.iloc[0] > 0 else np.nan
    digest = hashlib.sha256(pd.util.hash_pandas_object(data, index=True).values.tobytes())
    for file in [Path(__file__), *sorted((ROOT / "src/data_centre_rl").glob("*.py"))]:
        digest.update(file.read_bytes())
    spec = {
        "config": cfg,
        "variant": variant,
        "seeds": seeds,
        "folds": folds,
        "controllers": args.controllers,
        "budget": args.budget,
        "data_and_code": digest.hexdigest(),
        "dataset_fingerprint": store.fingerprint(data),
    }
    tag = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    out = args.output / f"{args.mode}-{args.budget}-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    write_checkpoint(out / "manifest.json", spec)
    allocation(data).to_csv(out / "allocation.csv", index=False)
    saved = None
    if not args.no_save:
        identifier = uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(spec, sort_keys=True)).hex
        saved = store.record(identifier)
        if not saved.exists():
            store.create(args.experiment_name or out.name, spec, identifier=identifier)
            store.table(saved, "source", data)
        store.atomic(saved / "allocation.csv", (out / "allocation.csv").read_bytes())
    with store.track_failures(saved):
        if any(name in args.controllers for name in ["DQN", "PPO"]):
            import torch

            torch.set_num_threads(1)
        results = []
        print(out, flush=True)
        for fold in folds:
            ctx = None
            for seed in seeds:
                for name in args.controllers:
                    key = {"experiment": fold, "variant": variant, "seed": seed, "controller": name}
                    path = out / f"{fold}-{seed}-{name}.json"
                    if path.exists():
                        results.append(json.loads(path.read_text()))
                        continue
                    if ctx is None:
                        fit_start = perf_counter()
                        ctx = prepare_experiment(
                            data,
                            split_name=fold,
                            variant=variant,
                            trees=cfg["trees"],
                            seed=cfg["model_seed"],
                        )
                        fit_seconds = perf_counter() - fit_start
                        if saved:
                            store.save_context(saved, ctx, "__" + fold.lower().replace("-", "_"))
                            if args.save_checkpoints:
                                store.save_model(saved, "transition_" + fold, ctx.model)
                    started = perf_counter()
                    run = run_controller(
                        ctx,
                        controller=name,
                        outlet_limit=cfg["outlet_limit"],
                        horizon=cfg["horizon"],
                        episodes_per_scenario=cfg["evaluation_episodes"],
                        seed=seed,
                        **cfg["budgets"][args.budget],
                    )
                    result = collect(run, ctx, interval)
                    result.update(
                        identity=key,
                        run_seconds=perf_counter() - started,
                        fit_seconds=fit_seconds,
                        selected_trees=ctx.model.n_estimators,
                    )
                    if saved:
                        store.save_controller(saved, run, fold, seed)
                        if args.save_checkpoints and run.agent is not None:
                            store.save_model(saved, f"{fold}_{seed}_{name}", run.agent)
                    write_checkpoint(path, result)
                    results.append(result)
                    print(
                        f"{len(results)}/{len(folds) * len(seeds) * len(args.controllers)} {fold} {seed} {name}",
                        flush=True,
                    )
        export(results, out)
        if saved:
            store.import_balanced(out, args.experiment_name)
    return out


if __name__ == "__main__":
    main()
