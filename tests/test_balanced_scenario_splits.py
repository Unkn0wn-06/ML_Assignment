from collections import Counter

import pandas as pd

from data_centre_rl.scenario_splits import (
    COMBINATIONS,
    FOUR_FOLDS,
    SCENARIOS,
    balanced_split,
    temporal_validation,
)


def test_allocation_and_fold_balance():
    rows = pd.DataFrame([{"scenario": s, "time": t} for s in SCENARIOS for t in range(9, -1, -1)])
    assert len(set(COMBINATIONS.values())) == 24
    assert set(Counter(s for key in FOUR_FOLDS for s in COMBINATIONS[key]).values()) == {1}
    assert set().union(*(set(COMBINATIONS[key]) for key in FOUR_FOLDS)) == SCENARIOS
    assert set(Counter(s for v in COMBINATIONS.values() for s in v).values()) == {6}
    for key in COMBINATIONS:
        train, test, held = balanced_split(rows, key)
        assert not held.intersection(train.scenario) and set(test.scenario) == held
        for frame, n in [(train, 3), (test, 1)]:
            names = frame.scenario.unique()
            assert len(names) == 4 * n
            assert set(Counter(s.split("_")[0] for s in names).values()) == {n}
            assert set(Counter(s.split("_")[1] for s in names).values()) == {n}
            assert frame.groupby("scenario").time.diff().dropna().gt(0).all()
        early, late = temporal_validation(train)
        assert (early.groupby("scenario").time.max() < late.groupby("scenario").time.min()).all()
