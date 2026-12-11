"""Verify historical controls and build equal-condition deadline comparison tables."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_centre_rl import experiment_store as store
from data_centre_rl.duration_results import metrics
from data_centre_rl.experiments import CONTROLLERS

ROOT = Path("artifacts/deadline")
STUDY = Path("artifacts/duration_studies/2026-12-07-ea947699244b4691a6ffff05d6185875")
DIAG = Path("artifacts/phase_6b_2r/1796625774961/manifest.json")


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(stage):
    frames = []
    timing = []
    if stage == "development":
        m = read(STUDY / "manifest.json")
        diag = read(DIAG)
        assert read(STUDY / "integrity.json") == diag["audit"]
        archive = []
        for spec in m["runs"]:
            s = read(STUDY / "runs" / (spec["id"] + ".json"))
            f = store.record(s["artifact"])
            meta = store.meta(f)
            cfg = meta["settings"]
            fold = spec["fold"]
            assert s["status"] == "completed" and meta["status"] == "complete"
            assert (
                spec["id"] == cfg["run_identity"]
                and digest(json.dumps(cfg, sort_keys=True).encode()) == s["settings_digest"]
            )
            assert (
                spec["implementation"] == diag["source_digest"]
                and spec["versions"] == diag["versions"]
            )
            assert spec["training_fingerprint"] == diag["folds"][fold]["training_fingerprint"]
            assert spec["validation_fingerprint"] == diag["folds"][fold]["validation_fingerprint"]
            assert (
                spec["variant"] == "Random forest (levels)"
                and spec["estimators"] == 50
                and spec["model_seed"] == 42
            )
            if spec["episodes"]:
                assert (
                    spec["episodes"] == 1000
                    and spec["training_options"]["alpha"] == 0.10
                    and spec["training_options"]["gamma"] == 0.90
                    and spec["schedule"] == "proportional"
                )
            assert all(digest((f / k).read_bytes()) == v for k, v in s["checksums"].items())
            ep = store.combined(f, "episodes").assign(fold=fold)
            assert len(ep) == 9
            frames.append(ep)
            timing.append(
                {
                    "fold": fold,
                    "seed": spec["seed"],
                    "controller": spec["algorithm"],
                    "training_seconds": cfg["training_seconds"],
                    "evaluation_seconds": cfg["evaluation_seconds"],
                }
            )
            archive.append(
                {
                    "fold": fold,
                    "seed": spec["seed"],
                    "controller": spec["algorithm"],
                    "artifact": s["artifact"],
                    "id": spec["id"],
                }
            )
        assert len(archive) == 48
        pd.DataFrame(archive).to_csv(ROOT / "verified_history.csv", index=False)
    for done in (ROOT / stage).rglob("complete.json"):
        r = read(done)
        assert all(digest((done.parent / k).read_bytes()) == v for k, v in r["hashes"].items())
        attrs = {k: r[k] for k in ("fold", "seed", "controller")}
        ep = pd.read_csv(done.parent / "episodes.csv")
        frames.append(ep.assign(**attrs))
        timing.append(
            attrs
            | {
                k: r[k]
                for k in (
                    "training_seconds",
                    "evaluation_seconds",
                    "transitions",
                    "training_episodes",
                    "optimizer_updates",
                )
            }
        )
    return pd.concat(frames, ignore_index=True), pd.DataFrame(timing)


def compare(stage, partial=False):
    rows, times = collect(stage)
    keys = ["fold", "seed", "controller"]
    base = rows[rows.controller == "Rule-based"]
    if not partial:
        assert len(times) == (84 if stage == "development" else 21) and set(rows.controller) == set(
            CONTROLLERS
        )
        assert set(times.seed) == {42, 43, 44} and not times.duplicated(keys).any()
        assert rows.groupby(keys).size().eq(9 if stage == "development" else 12).all()
        config = read(ROOT / "development.json")
        budget = config["budget"]
        assert times.loc[times.controller == "DQN", "transitions"].eq(budget).all()
        assert (
            times.loc[times.controller == "PPO", "transitions"]
            .eq(((budget + 255) // 256) * 256)
            .all()
        )
        assert times.loc[times.controller.isin(["DQN", "PPO"]), "optimizer_updates"].gt(0).all()
    runs = []
    scenarios = []
    for (fold, seed, name), ep in rows.groupby(keys):
        ref = base[(base.fold == fold) & (base.seed == seed)]
        assert not ref.empty
        result = metrics(ep, ref, 2, None)
        result["benchmark_met"] = (
            result["benchmark_met"]
            and result["completion_pct"] >= 100 * ref.steps.eq(ref.horizon).mean()
            and ep.terminated_serious.mean() <= ref.terminated_serious.mean()
        )
        runs.append({"fold": fold, "seed": seed, "controller": name} | result)
        for scenario, part in ep.groupby("scenario"):
            baseline = ref[ref.scenario == scenario]
            detail = metrics(part, baseline, 2, None)
            detail["benchmark_met"] = (
                detail["benchmark_met"]
                and part.steps.eq(part.horizon).mean() >= baseline.steps.eq(baseline.horizon).mean()
                and part.terminated_serious.mean() <= baseline.terminated_serious.mean()
            )
            scenarios.append(
                {"fold": fold, "seed": seed, "controller": name, "scenario": scenario} | detail
            )
    runs = pd.DataFrame(runs).merge(times, on=keys, validate="one_to_one")
    out = ROOT / ("partial" if partial else "results") / stage
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    pd.DataFrame(scenarios).to_csv(out / "scenarios.csv", index=False)
    rows.to_csv(out / "episodes.csv", index=False)
    cols = [
        "mean_power_kw",
        "power_saving_pct",
        "mean_pue",
        "mean_outlet_c",
        "episode_violation_pct",
        "pooled_violating_step_pct",
        "completion_pct",
        "switching_rate",
        "reward_per_step",
        "training_seconds",
        "evaluation_seconds",
    ]
    by = runs.groupby("controller")
    summary = (
        by[cols]
        .mean()
        .join(by.max_outlet_c.max())
        .join(by.benchmark_met.sum().rename("passing_runs"))
        .join(by.size().rename("runs"))
    )
    summary.to_csv(out / "summary.csv")
    for k in ["fold", "seed"]:
        runs.groupby(["controller", k])[cols].mean().to_csv(out / (k + ".csv"))
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    summary.power_saving_pct.sort_values().plot.barh(color="#277994", ax=ax)
    ax.axvline(1, color="#ac6528", linestyle="--", label="1% savings threshold")
    ax.set_xlabel("Mean simulated facility power savings vs hysteresis (%)")
    ax.set_ylabel("")
    ax.legend()
    fig.savefig(out / "power.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["development", "final"])
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    compare(args.stage, args.partial)
