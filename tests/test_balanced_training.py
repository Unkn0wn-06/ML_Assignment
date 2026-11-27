import numpy as np
import pandas as pd
import pytest

from data_centre_rl import experiments
from data_centre_rl.data import make_transition_table
from data_centre_rl.environment import DataCenterCoolingEnv
from data_centre_rl.scenario_splits import COMBINATIONS, SCENARIOS
from data_centre_rl.transition_model import TransitionModel


def test_balanced_rotation_and_infeasible(sample_data):
    model = TransitionModel(n_estimators=3).fit(make_transition_table(sample_data))
    env = DataCenterCoolingEnv(sample_data, model, balanced_seed=42)
    order = []
    for seed in range(7):
        _, info = env.reset(seed=seed)
        order.append(info["scenario"])
        env.step(1)
    assert all(len(set(order[i : i + 2])) == 2 for i in (0, 2, 4))
    assert sorted(e["steps"] for e in env.exposure.values()) == [3, 4]
    sample_data.loc[sample_data.configuration == "Wall", "Outlet Avg Temp"] = 40
    env = DataCenterCoolingEnv(sample_data, model, balanced_seed=42)
    assert env.infeasible and env.exposure[env.infeasible[0]]["eligible_starts"] == 0


@pytest.mark.parametrize("controller", ["Q-Learning", "SARSA", "DQN", "PPO"])
def test_frozen_testing_and_training_bounds(sample_data, monkeypatch, controller):
    if controller in {"DQN", "PPO"}:
        pytest.importorskip("stable_baselines3")
        import torch

        torch.set_num_threads(1)
    fold = next(iter(COMBINATIONS))
    template = sample_data.loc[sample_data.configuration == "Baseline"]
    rows = []
    for scenario in sorted(SCENARIOS):
        config, load = scenario.split("Test_")
        frame = template.assign(
            scenario=scenario, configuration=config, load_fraction=int(load[:-7]) / 100
        )
        if scenario in COMBINATIONS[fold]:
            frame = frame.assign(P_DC=1000)
            frame["Cooling Supply Average"] += 100
        rows.append(frame)
    context = experiments.prepare_experiment(
        pd.concat(rows, ignore_index=True), split_name=fold, trees=3, seed=0
    )
    assert context.supply_bounds[1] < 30 and context.training_data.P_DC.max() < 1000
    evaluate = experiments.evaluate_policy

    def checked(env, action_fn, **kw):
        assert env.termination_penalty_per_step < 100 and env.supply_bounds == context.supply_bounds
        if controller in {"DQN", "PPO"}:
            agent = next(
                cell.cell_contents
                for cell in action_fn.__closure__
                if hasattr(cell.cell_contents, "policy")
            )

            def snapshot():
                return {k: v.detach().numpy().copy() for k, v in agent.policy.state_dict().items()}
        else:
            agent = action_fn.__self__

            def snapshot():
                return {k: v.copy() for k, v in agent.q_values.items()}

        before = snapshot()
        result = evaluate(env, action_fn, **kw)
        after = snapshot()
        assert before.keys() == after.keys() and all(
            np.array_equal(v, after[k]) for k, v in before.items()
        )
        return result

    monkeypatch.setattr(experiments, "evaluate_policy", checked)
    result = experiments.run_controller(
        context,
        controller=controller,
        outlet_limit=29,
        horizon=2,
        episodes_per_scenario=1,
        tabular_episodes=12,
        deep_timesteps=32,
        seed=42,
    )
    assert not set(result.exposure.scenario).intersection(context.held_out_scenarios)
