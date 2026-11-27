"""Reproducible whole-scenario partitions for the four-by-four AAU design."""

from itertools import permutations

import pandas as pd

CONFIGURATIONS = ("Baseline", "Plate", "Wall", "PlateWall")
LOADS = (25, 50, 75, 100)
SCENARIOS = {f"{config}Test_{load}percent" for config in CONFIGURATIONS for load in LOADS}
COMBINATIONS = {
    f"MB-{index:02d}": tuple(
        f"{config}Test_{load}percent" for config, load in zip(CONFIGURATIONS, loads, strict=True)
    )
    for index, loads in enumerate(permutations(LOADS), 1)
}
FOUR_FOLDS = tuple(
    next(
        key
        for key, value in COMBINATIONS.items()
        if value
        == tuple(
            f"{config}Test_{LOADS[(i + offset) % 4]}percent"
            for i, config in enumerate(CONFIGURATIONS)
        )
    )
    for offset in range(4)
)


def balanced_split(data, identifier):
    if set(data.scenario.unique()) != SCENARIOS:
        raise ValueError("Mixed Balanced Scenarios requires the complete AAU four-by-four grid.")
    ordered = data.sort_values(["scenario", "time"])
    mask = ordered.scenario.isin(COMBINATIONS[identifier])
    return ordered.loc[~mask].copy(), ordered.loc[mask].copy(), set(COMBINATIONS[identifier])


def allocation(data):
    inventory = (
        data.groupby(["scenario", "configuration", "load_fraction"], as_index=False)
        .size()
        .rename(columns={"size": "observations"})
    )
    return pd.concat(
        [
            inventory.assign(
                experiment=key,
                partition=inventory.scenario.isin(test).map({True: "Test", False: "Train"}),
            )
            for key, test in COMBINATIONS.items()
        ],
        ignore_index=True,
    )


def temporal_validation(training):
    """Last fifth of each training scenario is used only to score candidates."""
    groups = training.sort_values(["scenario", "time"]).groupby("scenario", sort=False)
    early = groups.cumcount() < (groups.time.transform("size") * 0.8).astype(int)
    ordered = training.sort_values(["scenario", "time"])
    return ordered.loc[early], ordered.loc[~early]
