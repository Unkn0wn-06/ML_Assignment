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


# Drop the 100% member of each existing disjoint four-way rotation.
FINAL_SCENARIOS = {f"{config}Test_100percent" for config in CONFIGURATIONS}
DEVELOPMENT_SCENARIOS = SCENARIOS - FINAL_SCENARIOS
DURATION_FOLDS = {
    f"Duration-{i}": set(COMBINATIONS[key]) - FINAL_SCENARIOS
    for i, key in enumerate(FOUR_FOLDS, start=1)
}


GROUPED_FOLDS = {
    f"Duration-V2-{i}": {
        f"{config}Test_{load}percent"
        for config, load in zip(configs, (25, 50, 75), strict=True)
    }
    for i, configs in enumerate(
        [
            ("Baseline", "Plate", "Plate"),
            ("PlateWall", "Baseline", "Wall"),
            ("Wall", "Wall", "PlateWall"),
            ("Plate", "PlateWall", "Baseline"),
        ],
        start=1,
    )
}
DURATION_FOLDS.update(GROUPED_FOLDS)


def duration_split(data, identifier):
    development = data.loc[data.scenario.isin(DEVELOPMENT_SCENARIOS)]
    if set(development.scenario) != DEVELOPMENT_SCENARIOS:
        raise ValueError("Duration validation requires all twelve development scenarios")
    expected = (
        development.configuration
        + "Test_"
        + (development.load_fraction * 100).map("{:g}".format)
        + "percent"
    )
    if not expected.eq(development.scenario).all():
        raise ValueError("Scenario labels disagree with development load or configuration")
    validation = DURATION_FOLDS[identifier]
    mask = development.scenario.isin(validation)
    return development.loc[~mask].copy(), development.loc[mask].copy(), set(validation)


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
