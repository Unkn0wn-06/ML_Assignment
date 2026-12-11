import pickle

import numpy as np
import pandas as pd
import pytest

from data_centre_rl import experiment_store as store
from data_centre_rl.environment import DataCenterCoolingEnv
from data_centre_rl.tabular import SafetyStateEncoder, TabularAgent
from data_centre_rl.training import train_tabular
from data_centre_rl.training_history import (
    PENALTIES,
    TrainingMonitor,
    add_moving_averages,
    fixed_states,
    greedy_probe,
)


class SafeModel:
    def predict_one(self, features):
        return {
            "Outlet Avg Temp": 27.0,
            "Cooling Return Average": 24.0,
            "P_DC": 2.0,
            "PUE": 2.0,
            "CoP": 2.0,
        }


@pytest.mark.parametrize("algorithm", ["q_learning", "sarsa"])
def test_learning_is_identical_with_monitoring(sample_data, algorithm):
    def train(monitoring):
        env = DataCenterCoolingEnv(
            sample_data, SafeModel(), supply_bounds=(16, 23), episode_horizon=4
        )
        return train_tabular(
            env,
            sample_data,
            algorithm=algorithm,
            episodes=12,
            bins=5,
            seed=43,
            monitoring=monitoring,
        )

    plain = train(None)
    monitored = train({"probe_interval": 5, "moving_windows": [2, 3]})
    assert list(plain.learning_curve) == ["step", "reward"]
    pd.testing.assert_frame_equal(
        plain.learning_curve, monitored.learning_curve[["step", "reward"]]
    )
    for attribute in ["q_values", "visits"]:
        a, b = getattr(plain, attribute), getattr(monitored, attribute)
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    assert plain.rng.bit_generator.state == monitored.rng.bit_generator.state
    assert monitored.probe_history.episode.tolist() == [5, 10, 12]
    assert pd.isna(monitored.probe_history.action_changed_pct.iloc[0])
    history = monitored.learning_curve
    assert history.completed_horizon.all() and not history.early_termination.any()
    assert history.cumulative_steps.iloc[-1] == 48
    assert history.visited_states.iloc[-1] == len(plain.visits)
    assert history.visited_pairs.iloc[-1] == sum(np.count_nonzero(v) for v in plain.visits.values())
    assert history.trusted_pairs.iloc[-1] == sum(np.sum(v >= 10) for v in plain.visits.values())
    assert history.new_pairs.sum() == history.visited_pairs.iloc[-1]


@pytest.mark.parametrize(
    "actions,temperatures,rewards,end",
    [
        ([2], [31], [-12], "violation"),
        ([1, 2, 2], [29, 30, 29], [-2, -5, -3], "horizon"),
        ([1], [28], [-2], "data_end"),
    ],
)
def test_episode_metrics(sample_data, actions, temperatures, rewards, end):
    agent = TabularAgent(SafetyStateEncoder(29, (16, 23)), gamma=0.8)
    monitor = TrainingMonitor(sample_data, agent, probe_interval=0, moving_windows=[])
    monitor.begin_episode()
    state = (0, 1, 0, 1)
    for action, temp, reward in zip(actions, temperatures, rewards, strict=True):
        agent.visits[state][action] += 1
        info = {
            "P_DC": 2,
            "PUE": 1.8,
            "outlet_temperature": temp,
            "proposed_supply": 18,
            "violation": max(0, temp - 29),
            "terminated_serious": temp > 30.5,
            **dict.fromkeys(PENALTIES, 1.0),
        }
        monitor.transition(action, reward, info, agent.visits[state][action], 10)
    row = monitor.finish_episode(agent, 1, 1, 3, end == "violation", "sarsa", 42)
    n = len(actions)
    assert row["episode_total_reward"] == sum(rewards)
    assert row["average_reward_per_step"] == sum(rewards) / n
    assert row["discounted_return"] == pytest.approx(sum(0.8**i * r for i, r in enumerate(rewards)))
    assert row["violating_steps"] == sum(t > 29 for t in temperatures)
    assert row["violating_step_pct"] == 100 * row["violating_steps"] / n
    assert row["any_violation"] == any(t > 29 for t in temperatures)
    assert row["serious_steps"] == sum(t > 30.5 for t in temperatures)
    assert row["switching_rate"] == (0.5 if n == 3 else 0)
    assert row["end_reason"] == end and row["completed_horizon"] == (end == "horizon")
    assert row["early_termination"] == (end == "violation")
    assert row["pair_coverage_pct"] == 100 * len(set(actions)) / 486
    assert row["total_energy_penalty"] == n
    assert row["action_2_share"] == actions.count(2) / n
    assert "estimated_energy_kwh" not in row


def test_probe_is_deterministic_and_read_only(sample_data):
    agent = TabularAgent(SafetyStateEncoder(29, (16, 23)), seed=42)
    states = fixed_states(sample_data, agent.discretizer)
    assert states == fixed_states(sample_data.sample(frac=1, random_state=2), agent.discretizer)
    agent.visits[states[0]][2] = 10
    agent.q_values[states[0]][2] = 7
    agent.previous = np.ones(5)
    before = pickle.dumps(agent)
    actions, fallbacks = greedy_probe(agent, states)
    assert pickle.dumps(agent) == before
    assert actions[0] == 2 and fallbacks == len(states) - 1
    np.testing.assert_array_equal(actions[1:], 1)

    monitor = TrainingMonitor(sample_data, agent, probe_interval=50, moving_windows=[])
    monitor.checkpoint(agent, 50, "sarsa", 42)
    agent.visits[states[0]][2] = 0
    monitor.checkpoint(agent, 100, "sarsa", 42)
    last = monitor.probes[-1]
    assert last["action_changed_pct"] == pytest.approx(100 / len(states))
    assert last["trusted_states"] == 0 and last["fallback_pct"] == 100
    _, count = greedy_probe(agent, states)
    assert count == len(states)


def test_unknown_interval_and_empty_episode(sample_data):
    agent = TabularAgent(SafetyStateEncoder(29, (16, 23)))
    irregular = sample_data.copy()
    irregular.loc[0, "time"] += 1
    monitor = TrainingMonitor(irregular, agent, probe_interval=0, moving_windows=[], step_minutes=2)
    assert monitor.step_minutes is None
    monitor.begin_episode()
    with pytest.raises(ValueError, match="at least one"):
        monitor.finish_episode(agent, 1, 1, 3, False, "sarsa", 42)


def test_rolling_means_and_historical_table(tmp_path):
    history = pd.DataFrame(
        {"step": [1, 2, 3], "reward": [2.0, 4.0, 9.0], "episode_total_reward": [2.0, 8.0, 27.0]}
    )
    new = add_moving_averages(history, [2])
    assert pd.isna(new.episode_total_reward_ma2.iloc[0])
    assert new.episode_total_reward_ma2.iloc[1:].tolist() == [5.0, 17.5]
    pd.testing.assert_frame_equal(new[history.columns], history)
    old = history[["step", "reward"]]
    store.table(tmp_path, "learning", old)
    pd.testing.assert_frame_equal(
        add_moving_averages(store.combined(tmp_path, "learning"), [50]), old
    )
    with pytest.raises(ValueError):
        add_moving_averages(old, [0])
