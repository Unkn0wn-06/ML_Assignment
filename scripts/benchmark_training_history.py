"""Measure monitoring overhead on matched short synthetic runs without writing experiments."""

from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from data_centre_rl.data import make_transition_table
from data_centre_rl.environment import DataCenterCoolingEnv
from data_centre_rl.training import train_tabular
from data_centre_rl.transition_model import TransitionModel


def main():
    t = np.arange(80)
    data = pd.DataFrame(
        {
            "time": t * 2,
            "scenario": "BaselineTest_25percent",
            "configuration": "Baseline",
            "load_fraction": 0.25,
            "Inlet Temp Avg": 20 + t * 0.01,
            "Outlet Avg Temp": 26 + np.sin(t * 0.1),
            "Cooling Supply Average": 18 + np.cos(t * 0.1),
            "Cooling Return Average": 24 + t * 0.01,
            "P_IT": 1.0,
            "P_DC": 2 + t * 0.002,
            "PUE": 2 + t * 0.002,
            "CoP": 2.0,
        }
    )
    model = TransitionModel(n_estimators=8, random_state=42).fit(make_transition_table(data))
    bounds = model.observed_supply_bounds(data)
    for algorithm in ("q_learning", "sarsa"):
        times = {False: [], True: []}
        for pair in range(6):
            for enabled in (False, True) if pair % 2 == 0 else (True, False):
                env = DataCenterCoolingEnv(data, model, supply_bounds=bounds, episode_horizon=20)
                start = perf_counter()
                agent = train_tabular(
                    env,
                    data,
                    episodes=20,
                    bins=5,
                    seed=42,
                    algorithm=algorithm,
                    monitoring={"probe_interval": 5, "moving_windows": [50, 100]}
                    if enabled
                    else None,
                )
                elapsed = perf_counter() - start
                if pair:
                    times[enabled].append(elapsed)
                if enabled and pair == 5:
                    print(
                        agent.learning_curve[
                            [
                                "episode",
                                "steps",
                                "episode_total_reward",
                                "reward",
                                "discounted_return",
                                "mean_p_dc_kw",
                                "violating_step_pct",
                                "switching_rate",
                                "visited_pairs",
                                "trusted_pairs",
                            ]
                        ]
                        .tail(1)
                        .to_string(index=False)
                    )
        off, on = median(times[False]), median(times[True])
        print(f"{algorithm}: off {off:.5f} s, on {on:.5f} s, overhead {100 * (on / off - 1):.1f}%")


if __name__ == "__main__":
    main()
