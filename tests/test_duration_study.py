import itertools
import json

import pandas as pd
import pytest

from data_centre_rl import duration_study as study
from data_centre_rl.scenario_splits import (
    DEVELOPMENT_SCENARIOS,
    DURATION_FOLDS,
    FINAL_SCENARIOS,
    SCENARIOS,
    duration_split,
)
from data_centre_rl.training import epsilon_schedule
from data_centre_rl.transition_model import VARIANTS, TransitionModel


@pytest.mark.parametrize("episodes", [300, 500, 1000, 2000, 5000, 10000])
@pytest.mark.parametrize("mode", ["proportional", "fixed"])
def test_schedule(episodes, mode):
    curve = epsilon_schedule(episodes, decay_mode=mode)
    decay = round(0.6 * episodes) if mode == "proportional" else 180
    assert len(curve) == episodes
    assert curve[0] == 1
    assert curve[decay - 2] == pytest.approx(0.05 + 0.95 / (decay - 1))
    assert curve[decay - 1 :] == (0.05,) * (episodes - decay + 1)
    assert all(a >= b >= 0.05 for a, b in itertools.pairwise(curve))


def test_short_budgets():
    assert epsilon_schedule(1) == (1.0,)
    assert epsilon_schedule(2) == (1.0, 0.05)
    assert epsilon_schedule(1, decay_mode="fixed") == (1.0,)
    assert (
        epsilon_schedule(12, decay_mode="fixed") == epsilon_schedule(300, decay_mode="fixed")[:12]
    )
    assert epsilon_schedule(12, decay_mode="fixed")[-1] > 0.05


@pytest.mark.parametrize(
    "options",
    [
        {"episodes": 0},
        {"episodes": 1.5},
        {"epsilon_end": -0.1},
        {"epsilon_start": 1.1},
        {"epsilon_end": 0.8, "epsilon_start": 0.5},
        {"decay_fraction": 0},
        {"decay_fraction": 1.1},
        {"epsilon_end": float("nan")},
        {"decay_mode": "unknown"},
        {"fixed_decay_episodes": 0},
    ],
)
def test_invalid_schedule(options):
    with pytest.raises(ValueError):
        epsilon_schedule(**({"episodes": 20} | options))


@pytest.fixture
def grid(sample_data):
    frames = []
    for scenario in sorted(SCENARIOS):
        config, load = scenario.split("Test_")
        frames.append(
            sample_data.iloc[:8].assign(
                scenario=scenario,
                configuration=config,
                load_fraction=int(load.removesuffix("percent")) / 100,
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_fold_inventory(grid):
    config = study.load_config()
    assert config["episode_budgets"] == [300, 500, 1000, 2000, 5000]
    assert config["optional_episode_budgets"] == [10000]
    seen = set()
    for fold in config["folds"]:
        train, valid, names = duration_split(grid, fold)
        assert train.scenario.nunique() == 9 and valid.scenario.nunique() == 3
        assert set(valid.load_fraction) == {0.25, 0.5, 0.75}
        assert not (names & seen or names & set(train.scenario))
        assert names | set(train.scenario) == DEVELOPMENT_SCENARIOS
        seen.update(names)
    assert seen == SCENARIOS - FINAL_SCENARIOS
    with pytest.raises(ValueError):
        duration_split(grid[grid.scenario != next(iter(seen))], config["folds"][0])


def test_fitted_partition_and_effective_records(grid, monkeypatch, tmp_path):
    config = study.load_config()
    # Tiny synthetic settings exercise the normal adapter without launching the study.
    config.update(episode_budgets=[2], estimators=2)
    fold = config["folds"][0]
    held = grid.scenario.isin(DURATION_FOLDS[fold] | FINAL_SCENARIOS)
    grid.loc[held, ["P_DC", "Cooling Supply Average"]] = 999
    original = TransitionModel.fit
    fits = []

    def observe(model, transitions):
        fits.append(set(transitions.scenario))
        return original(model, transitions)

    monkeypatch.setattr(TransitionModel, "fit", observe)
    monkeypatch.setenv("COOLING_RL_LIBRARY", str(tmp_path))
    ctx = study.prepare_fold(grid, config, fold, VARIANTS[0])
    for controller, mode in [("Q-Learning", "proportional"), ("SARSA", "fixed")]:
        folder = study.run_setting(
            ctx, config, controller=controller, episodes=2, seed=42, schedule=mode
        )
        record = json.loads((folder / "metadata.json").read_bytes())
        settings = record["settings"]
        assert record["status"] == "complete" and settings["encoder"] == "SafetyStateEncoder"
        assert settings["termination_penalty_per_step"] == 3 and max(settings["supply_bounds"]) < 20
        assert settings["action_supply_deltas_c"] == [0.5, 0, -0.5]
        assert settings["training_options"]["decay_mode"] == mode
        probe = pd.read_csv(next(folder.glob("probe__*.csv")))
        history = pd.read_csv(next(folder.glob("learning__*.csv")))
        assert probe.episode.tolist() == [2] and history.episode.tolist() == [1, 2]
        assert settings["final_coverage"]["visited_pairs"] == history.visited_pairs.iloc[-1]
        assert settings["history_schema"] == 1 and settings["training_seconds"] > 0
        assert (
            history.estimated_energy_kwh - history.mean_p_dc_kw * history.steps * 2 / 60
        ).abs().max() < 1e-10
        assert settings["last_training_epsilon"] == epsilon_schedule(2, decay_mode=mode)[-1]
    assert fits == [DEVELOPMENT_SCENARIOS - DURATION_FOLDS[fold]]
    with pytest.raises(ValueError):
        study.run_setting(ctx, config, controller="SARSA", episodes=10000, seed=42)
