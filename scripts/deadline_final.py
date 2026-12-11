"""Freeze all seven configurations and gate full-load evaluation on trace independence."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from data_centre_rl.data import attach_metadata
from data_centre_rl.experiments import CONTROLLERS
from data_centre_rl.scenario_splits import FINAL_SCENARIOS


def run_final(data):
    from deadline_run import ROOT, execute, read, save, sha

    freeze = ROOT / "final_freeze.json"
    cfg = {
        "controllers": list(CONTROLLERS),
        "seeds": [42, 43, 44],
        "selection": "All requested controllers, independent of development rankings. No winners selected.",
        "simulator": "RF levels, 50 estimators, seed 42, fit once on all twelve development scenarios",
        "development": read(ROOT / "development.json"),
        "tabular": read(Path("configs/training_duration.json")),
        "fixed_target_c": 20,
        "episodes_per_scenario": 3,
        "horizon": 50,
        "outlet_limit_c": 29,
        "safety": "Safe eligible starts only, original refined termination; record missing scenarios",
        "comparison": "seed + sorted eligible scenario index * 100 + episode; identical matches required; 1% savings plus non-worsening episode/step violations, serious events and completion vs hysteresis",
        "deep": "Original DQN and PPO settings; deterministic inference, no holdout selection",
        "source_hashes": {p.name: sha(p) for p in Path("src/data_centre_rl").glob("*.py")},
    }
    if freeze.exists():
        assert read(freeze) == cfg
    else:
        save(freeze, cfg)
    final = []
    hashes = {}
    for name in sorted(FINAL_SCENARIOS):
        path = Path("data/raw/AAU") / (name + ".csv")
        final.append(attach_metadata(pd.read_csv(path), path.name))
        hashes[name] = sha(path)
    va = pd.concat(final, ignore_index=True)
    frames = {
        name: g.sort_values("time").set_index("time")
        for name, g in pd.concat([data, va]).groupby("scenario")
    }
    conflicts = []
    for (a, x), (b, y) in combinations(frames.items(), 2):
        if not ({a, b} & FINAL_SCENARIOS) or not x.index.equals(y.index):
            continue
        same = [
            col
            for col in (
                "Inlet Temp Avg",
                "Cooling Supply Average",
                "Outlet Avg Temp",
                "Cooling Return Average",
                "P_DC",
                "PUE",
            )
            if np.array_equal(x[col], y[col])
        ]
        if same:
            conflicts.append(
                {
                    "pair": [a, b],
                    "channels": same,
                    "cross_boundary": len({a, b} & FINAL_SCENARIOS) == 1,
                }
            )
    gate = {
        "freeze_sha256": sha(freeze),
        "input_sha256": hashes,
        "aligned_matches": conflicts,
        "prior_inspection": "docs/ui/REPORT.md records prior full-load inspection",
    }
    save(ROOT / "final_integrity.json", gate)
    if any(c["cross_boundary"] for c in conflicts):
        (ROOT / "final_blocked.txt").write_text(
            "Cross-partition identical full measurement trace(s). Final training and scoring stopped before evaluation. See final_integrity.json."
        )
        return
    execute(
        data, va, "100pct", "final", list(CONTROLLERS), cfg["seeds"], cfg["development"]["budget"]
    )
