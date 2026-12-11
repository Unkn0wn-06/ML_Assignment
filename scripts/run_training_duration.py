"""Plan or execute independent AAU duration settings. Default operation is a dry run."""

import argparse
import hashlib
import json
import platform
import uuid
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn

from data_centre_rl import duration_study as study
from data_centre_rl import experiment_store as store
from data_centre_rl.data import load_csv_directory
from data_centre_rl.duration_integrity import audit_partitions
from data_centre_rl.duration_results import export_summaries
from data_centre_rl.environment import RewardWeights
from data_centre_rl.scenario_splits import duration_split
from data_centre_rl.transition_model import VARIANTS, TransitionModel

VARIANT = dict(zip(("levels", "deltas", "monotone"), VARIANTS, strict=True))
AGENTS = ["Q-Learning", "SARSA"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=study.CONFIG)
    p.add_argument("--data-dir", type=Path, default=store.ROOT / "data/raw/AAU")
    p.add_argument("--output", type=Path, default=store.ROOT / "artifacts/duration_studies")
    p.add_argument("--budgets", nargs="+", type=int)
    p.add_argument("--algorithms", nargs="+", choices=AGENTS, default=AGENTS)
    p.add_argument("--variants", nargs="+", choices=VARIANT, default=list(VARIANT))
    p.add_argument("--folds", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--surrogate-seed", type=int)
    p.add_argument("--schedules", nargs="+", choices=["proportional", "fixed"])
    p.add_argument("--probe-interval", type=int)
    p.add_argument("--moving-windows", nargs="+", type=int)
    p.add_argument("--no-monitoring", action="store_true")
    p.add_argument("--pilot", action="store_true", help="Allow the 20-episode smoke budget")
    p.add_argument("--optional", action="store_true", help="Allow explicit 10000-episode selection")
    p.add_argument("--resume", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    return p


def configure(args, cfg):
    if args.surrogate_seed is not None:
        cfg["surrogate_seed"] = args.surrogate_seed
    if args.seeds:
        cfg["agent_seeds"] = args.seeds
    if min(*cfg["agent_seeds"], cfg["surrogate_seed"]) < 0:
        raise ValueError("Seeds must be non-negative")
    if args.probe_interval is not None:
        if args.probe_interval < 0:
            raise ValueError("Probe interval must be non-negative")
        cfg["monitoring"]["probe_interval"] = args.probe_interval
    if args.moving_windows:
        if min(args.moving_windows) < 1:
            raise ValueError("Moving windows must be positive")
        cfg["monitoring"]["moving_windows"] = args.moving_windows
    if args.no_monitoring:
        cfg["monitoring"] = None
    budgets = args.budgets or cfg["episode_budgets"]
    allowed = (
        cfg["episode_budgets"]
        + (cfg["optional_episode_budgets"] if args.optional else [])
        + ([20] if args.pilot else [])
    )
    if set(budgets) - set(allowed) or min(budgets) < 1:
        raise ValueError("Invalid budget; 20 requires --pilot and 10000 requires --optional")
    if set(args.folds or []) - set(cfg["folds"]):
        raise ValueError("Unknown development fold")
    return budgets


def plan(data, cfg, args):
    budgets = configure(args, cfg)
    source = hashlib.sha256()
    for path in [*sorted((store.ROOT / "src/data_centre_rl").glob("*.py")), Path(__file__)]:
        source.update(path.read_bytes())
    records = {}
    for fold in args.folds or cfg["folds"]:
        train, valid, names = duration_split(data, fold)
        intervals = valid.sort_values(["scenario", "time"]).groupby("scenario").time.diff().dropna()
        weights = RewardWeights()
        common = {
            "fold": fold,
            "model_seed": cfg["surrogate_seed"],
            "estimators": cfg["estimators"],
            "environment": cfg["controller_options"],
            "reward_weights": asdict(weights),
            "hysteresis": {"release_band_c": 0.5, "minimum_hold_steps": 5},
            "terminal_coefficient": float(
                np.ceil(weights.energy * train.P_DC.max() + weights.pue * train.PUE.max())
            ),
            "supply_bounds": TransitionModel.observed_supply_bounds(train),
            "action_supply_deltas": [0.5, 0, -0.5],
            "training_fingerprint": store.fingerprint(train),
            "validation_fingerprint": store.fingerprint(valid),
            "train_scenarios": sorted(train.scenario.unique()),
            "validation_scenarios": sorted(names),
            "step_minutes": 2 if len(intervals) and intervals.eq(2).all() else None,
            "implementation": source.hexdigest(),
            "versions": [
                platform.python_version(),
                np.__version__,
                pd.__version__,
                sklearn.__version__,
            ],
            "schema": 1,
        }
        for variant, seed in product(args.variants, cfg["agent_seeds"]):

            def register(algorithm, episodes, schedule, common=common, variant=variant, seed=seed):
                rl = algorithm in AGENTS
                spec = common | {
                    "variant": VARIANT[variant],
                    "algorithm": algorithm,
                    "seed": seed,
                    "episodes": episodes,
                    "schedule": schedule,
                    "monitoring": cfg["monitoring"] if rl else None,
                    "training_options": cfg["training_options"] if rl else None,
                }
                key = digest(json.dumps(spec, sort_keys=True).encode())
                records[key] = spec | {"id": key}

            for baseline in study.BASELINES:
                register(baseline, 0, None)
            for episodes, algorithm, mode in product(
                budgets, args.algorithms, args.schedules or [cfg["primary_schedule"]]
            ):
                opts = cfg["training_options"]
                same = round(episodes * opts["decay_fraction"]) == opts["fixed_decay_episodes"]
                register(algorithm, episodes, "proportional" if same else mode)
    return list(records.values())


def verified(spec, r):
    if r.get("status") != "completed" or r.get("id") != spec["id"]:
        return False
    try:
        folder = store.record(r["artifact"])
        meta = store.meta(folder)
        if meta["status"] != "complete" or meta["settings"]["run_identity"] != spec["id"]:
            return False
        if digest(json.dumps(meta["settings"], sort_keys=True).encode()) != r["settings_digest"]:
            return False
        checks = r["checksums"]
        required = ["source.csv", "allocation.csv", "timings__", "episodes__", "replay__"]
        if spec["episodes"]:
            required += ["learning__", "checkpoint_agent.joblib"]
            if (spec["monitoring"] or {}).get("probe_interval"):
                required += ["probe__"]
        return all(any(name.startswith(prefix) for name in checks) for prefix in required) and all(
            digest((folder / name).read_bytes()) == checksum for name, checksum in checks.items()
        )
    except (KeyError, OSError, ValueError, TypeError):
        return False


def history(root, specs):
    wanted = {s["id"]: s for s in specs}
    found = {}
    for p in sorted(root.glob("*/runs/*.json"), reverse=True):
        if p.stem in wanted and p.stem not in found:
            try:
                r = json.loads(p.read_bytes())
                if verified(wanted[p.stem], r):
                    found[p.stem] = r
            except (OSError, ValueError):
                continue
    return found


def estimate(specs, observations):
    if not specs:
        return {"remaining_seconds": 0, "output_bytes": 0, "training_seconds": 0}
    if not observations:
        return {}
    training = overhead = size = 0.0
    for s in specs:
        group = [r for r in observations if bool(r["episodes"]) == bool(s["episodes"])]
        if not group:
            return {}
        similar = [
            r for r in group if r["variant"] == s["variant"] and r["algorithm"] == s["algorithm"]
        ]
        group = similar or [r for r in group if r["algorithm"] == s["algorithm"]] or group
        # Prefer the longest measured budget as a scaling reference.
        ref = max(group, key=lambda r: r["episodes"])
        factor = s["episodes"] / ref["episodes"] if s["episodes"] else 1
        training += ref["training_seconds"] * factor
        overhead += ref["run_seconds"] - ref["training_seconds"]
        size += ref["bytes"] - ref["history_bytes"] + ref["history_bytes"] * factor
    fits = len({(s["fold"], s["variant"]) for s in specs})
    return {
        "training_seconds": round(training, 2),
        "remaining_seconds": round(
            training + overhead + fits * mean(r["fit_seconds"] for r in observations), 2
        ),
        "output_bytes": round(size),
    }


def execute(args, data, cfg):
    specs = plan(data, cfg, args)
    job = args.output / (store.now()[:10] + "-" + uuid.uuid4().hex)
    job.mkdir(parents=True)
    audit = audit_partitions(data, args.folds or cfg["folds"])
    store.write_json(job / "integrity.json", audit)
    if audit["conflicts"]:
        raise ValueError(f"Cross-partition thermal group: {audit['conflicts']}. Audit: {job}")
    old = history(args.output, specs)
    pending = [s for s in specs if s["id"] not in old or not args.resume]
    groups = {(s["fold"], s["variant"]) for s in specs}
    report = {
        "integrity_audit": "integrity.json",
        "rl_runs": sum(s["episodes"] > 0 for s in specs),
        "baselines": sum(not s["episodes"] for s in specs),
        "surrogate_groups": len(groups),
        "remaining_fits": len({(s["fold"], s["variant"]) for s in pending}),
        "max_training_steps": sum(s["episodes"] * s["environment"]["horizon"] for s in specs),
        "compatible_completed": len(old),
        "remaining": len(pending),
        "output": str(job.resolve()),
        "library": str(store.library().resolve()),
        "estimate": estimate(pending, list(old.values())),
    }
    store.write_json(job / "manifest.json", {"plan": report, "runs": specs})
    print(json.dumps(report, indent=2), flush=True)
    records = {
        s["id"]: old[s["id"]]
        if args.resume and s["id"] in old
        else {"status": "pending", "id": s["id"]}
        for s in specs
    }
    for key, r in records.items():
        store.write_json(job / "runs" / (key + ".json"), r)
    if not args.execute:
        return job
    started = perf_counter()
    last_group = None
    for index, s in enumerate(pending):
        key = s["id"]
        path = job / "runs" / (key + ".json")
        r = {"id": key, "status": "running", "started": store.now()}
        store.write_json(path, r)
        print(
            f"Starting {s['algorithm']} · {s['variant']} · {s['fold']} · budget {s['episodes']} · seed {s['seed']}",
            flush=True,
        )
        try:
            group = (s["fold"], s["variant"])
            if group != last_group:
                begin = perf_counter()
                ctx = study.prepare_fold(data, cfg, *group)
                fit_seconds = perf_counter() - begin
                last_group = group
            begin = perf_counter()
            folder = study.run_setting(
                ctx,
                cfg,
                controller=s["algorithm"],
                episodes=s["episodes"],
                seed=s["seed"],
                schedule=s["schedule"],
                optional=args.optional,
                pilot=args.pilot,
                identity=key,
            )
            config = store.meta(folder)["settings"]
            files = list(folder.iterdir())
            r.update(
                status="completed",
                artifact=folder.name,
                settings_digest=digest(json.dumps(config, sort_keys=True).encode()),
                checksums={
                    p.name: digest(p.read_bytes()) for p in files if p.name != "metadata.json"
                },
                bytes=sum(p.stat().st_size for p in files),
                history_bytes=sum(
                    p.stat().st_size for p in files if p.name.startswith(("learning__", "probe__"))
                ),
                algorithm=s["algorithm"],
                episodes=s["episodes"],
                variant=s["variant"],
                training_seconds=config["training_seconds"],
                fit_seconds=fit_seconds,
                run_seconds=perf_counter() - begin,
            )
            if not verified(s, r):
                raise ValueError("Result verification failed")
        except Exception as error:  # noqa: BLE001 - persist this run failure and finish independent runs
            r.update(status="failed", error=f"{type(error).__name__}: {error}")
        r["finished"] = store.now()
        store.write_json(path, r)
        records[key] = r
        done = [v for v in records.values() if v["status"] == "completed"]
        eta = estimate(pending[index + 1 :], done).get("remaining_seconds", "unknown")
        print(
            f"{s['algorithm']} {group} budget={s['episodes']} seed={s['seed']} {r['status']} {r.get('error', '')} | completed={len(done)} remaining={len(pending) - index - 1} elapsed={perf_counter() - started:.2f}s ETA={eta}s",
            flush=True,
        )
    export_summaries(job, specs, records)
    store.write_json(
        job / "execution.json",
        {
            "elapsed_seconds": perf_counter() - started,
            "executed": len(pending),
            "failed": sum(v["status"] == "failed" for v in records.values()),
        },
    )
    if any(v["status"] == "failed" for v in records.values()):
        raise RuntimeError(f"Some runs failed. Inspect {job} and use --resume.")
    return job


def main(argv=None):
    args = parser().parse_args(argv)
    return execute(args, load_csv_directory(args.data_dir), study.load_config(args.config))


if __name__ == "__main__":
    main()
