from data_centre_rl.environment import DataCenterCoolingEnv


class ConstantModel:
    def __init__(self, outlet):
        self.outlet = outlet

    def predict_one(self, features):
        return {"Outlet Avg Temp": self.outlet, "Cooling Return Average": 24, "P_DC": 2, "PUE": 2}


def test_termination_cost_and_legacy(sample_data):
    data = sample_data.assign(P_DC=2, PUE=2)

    def rollout(outlet, legacy=False):
        env = DataCenterCoolingEnv(
            data,
            ConstantModel(outlet),
            supply_bounds=(16, 23),
            episode_horizon=5,
            legacy_termination=legacy,
        )
        env.reset(seed=42)
        rewards = []
        for _ in range(5):
            _, reward, done, truncated, info = env.step(1)
            rewards.append(reward)
            if done or truncated:
                break
        return rewards, info

    safe, _ = rollout(29)
    mild, info = rollout(29.1)
    assert len(mild) == 5 and info["temperature_penalty"] > 0
    early, info = rollout(30.6)
    assert len(early) == 1 and info["termination_penalty"] == 3 * 4
    assert sum(early) < sum(safe) == -15
    legacy, info = rollout(29.1, True)
    assert len(legacy) == 1 and info["termination_penalty"] == 0


def test_discounted_serious_exit_cost(sample_data):
    """Compare identical safe prefixes with a serious exit at different times."""
    import pytest

    gamma, horizon = 0.9, 5
    data = sample_data.assign(P_DC=4, PUE=2)

    def discounted(exit_step):
        model = ConstantModel(28)
        env = DataCenterCoolingEnv(data, model, episode_horizon=horizon, supply_bounds=(16, 23))
        env.reset(seed=42)
        value = 0
        for step in range(horizon):
            model.outlet = 31 if step == exit_step else 28
            _, reward, done, truncated, info = env.step(1)
            value += gamma**step * reward
            if done:
                assert info["termination_penalty"] == 5 * (horizon - step - 1)
                break
            if truncated:
                break
        return value

    safe = discounted(None)
    assert safe == pytest.approx(-3 * sum(gamma**i for i in range(horizon)))
    for step in (0, 2, 3):
        prefix = -3 * sum(gamma**i for i in range(step))
        expected = prefix - gamma**step * (3 + 10 * 2**2 + 5 * (horizon - step - 1))
        assert discounted(step) == pytest.approx(expected)
        assert expected < safe


def test_best_early_return_is_below_worst_safe_return(sample_data):
    from itertools import product

    class ControlledModel:
        def predict_one(self, row):
            unsafe = row["Cooling Supply Average"] >= 18.99
            return {
                "Outlet Avg Temp": 31 if unsafe else 28,
                "Cooling Return Average": 24,
                "P_DC": 1 if unsafe else 2,
                "PUE": 2,
            }

    data = sample_data.assign(P_DC=2, PUE=2)
    data["Cooling Supply Average"] = 18
    env = DataCenterCoolingEnv(data, ControlledModel(), episode_horizon=4, supply_bounds=(16, 22))
    early, full = [], []
    for actions in product(range(3), repeat=4):
        env.reset(seed=42)
        total = 0
        for action in actions:
            _, reward, done, truncated, _ = env.step(action)
            total += reward
            if done or truncated:
                if done and not truncated:
                    early.append(total)
                elif not done:
                    full.append(total)
                break
    assert max(early) < min(full)
