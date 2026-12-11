import numpy as np

from data_centre_rl.baselines import FixedPolicy


def test_fixed_target_approaches_and_holds_nearest_reachable_setting():
    policy = FixedPolicy()
    for supply, action in [(22, 2), (19, 0), (19.75, 1), (20.25, 1), (20, 1)]:
        assert policy.predict(np.array([25, 27, supply, 23, 1])) == action
    historical = FixedPolicy.__new__(FixedPolicy)
    assert historical.predict(np.array([25, 27, 22, 23, 1])) == 1
