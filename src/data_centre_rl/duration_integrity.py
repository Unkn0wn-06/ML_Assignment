"""Audit aligned development traces before planning, artifact reuse or surrogate fitting."""

from itertools import combinations

import numpy as np

from .scenario_splits import DEVELOPMENT_SCENARIOS, GROUPED_FOLDS, duration_split

KNOWN_GROUPS = (
    ("PlateTest_50percent", "PlateTest_75percent"),
    ("WallTest_25percent", "PlateWallTest_75percent"),
)
TARGETS = ("Outlet Avg Temp", "Cooling Return Average")
INPUTS = ("Inlet Temp Avg", "Cooling Supply Average")


def audit_partitions(data, folds):
    development = data.loc[data.scenario.isin(DEVELOPMENT_SCENARIOS)]
    frames = {
        name: rows.sort_values("time").set_index("time")
        for name, rows in development.groupby("scenario")
    }
    if set(frames) != DEVELOPMENT_SCENARIOS:
        raise ValueError("Integrity check requires all twelve development scenarios")
    for name, frame in frames.items():
        if len(frame) < 2 or not frame.index.is_unique or frame.index.hasnans:
            raise ValueError(f"Cannot align transition timestamps for {name}")
    matches = []
    for (a, x), (b, y) in combinations(frames.items(), 2):
        if not x.index.equals(y.index):
            continue
        targets = [c for c in TARGETS if np.array_equal(x[c].iloc[1:], y[c].iloc[1:])]
        inputs = [c for c in INPUTS if np.array_equal(x[c], y[c])]
        if targets or inputs:
            matches.append({"pair": [a, b], "targets": targets, "inputs": inputs, "rows": len(x)})

    partitions = {}
    conflicts = []
    for fold in folds:
        train, valid, names = duration_split(development, fold)
        partitions[fold] = {"training_rows": len(train), "validation_rows": len(valid)}
        groups = {tuple(m["pair"]) for m in matches if m["targets"]}
        if fold in GROUPED_FOLDS:
            groups.update(tuple(sorted(pair)) for pair in KNOWN_GROUPS)
        for pair in sorted(groups):
            if len(names.intersection(pair)) == 1:
                conflicts.append({"fold": fold, "separated": list(pair)})
    return {
        "development_scenarios": len(frames),
        "pairs_checked": len(list(combinations(frames, 2))),
        "matches": matches,
        "partitions": partitions,
        "conflicts": conflicts,
    }
