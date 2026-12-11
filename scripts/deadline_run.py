"""Deadline comparisons. Run from the balanced repository root."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from torch.optim.optimizer import register_optimizer_step_post_hook

from data_centre_rl.baselines import RuleBasedPolicy, ThresholdPolicy
from data_centre_rl.data import make_transition_table
from data_centre_rl.environment import DataCenterCoolingEnv
from data_centre_rl.evaluation import evaluate_policy
from data_centre_rl.scenario_splits import GROUPED_FOLDS, duration_split
from data_centre_rl.training import model_action, train_dqn, train_ppo, train_tabular
from data_centre_rl.transition_model import TransitionModel

ROOT = Path("artifacts/deadline")
DIAG = Path("artifacts/phase_6b_2r/1796625774961")
sys.path.insert(0, str(DIAG.resolve()))
from response import develop, guard, read, sha


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2))


def execute(tr, va, fold, mode, controllers, seeds, budget):
    model = TransitionModel(42, 50).fit(make_transition_table(tr))
    bounds = model.observed_supply_bounds(tr)
    opts = {
        "supply_bounds": bounds,
        "episode_horizon": 50,
        "termination_penalty_per_step": float(np.ceil(tr.P_DC.max() + 0.5 * tr.PUE.max())),
    }
    for seed in seeds:
        for name in controllers:
            d = ROOT / mode / fold / str(seed) / name
            d.mkdir(exist_ok=True, parents=True)
            done = d / "complete.json"
            if done.exists():
                r = read(done)
                assert all(sha(d / f) == v for f, v in r["hashes"].items())
                continue
            env = DataCenterCoolingEnv(tr, model, **opts)
            ev = DataCenterCoolingEnv(va, model, **opts)
            start = perf_counter()
            updates = 0

            def count(*_):
                nonlocal updates
                updates += 1

            if name in ("DQN", "PPO"):
                handle = register_optimizer_step_post_hook(count)
                try:
                    agent = (train_dqn if name == "DQN" else train_ppo)(
                        env, total_timesteps=budget, seed=seed
                    )
                finally:
                    handle.remove()
                assert updates > 0
                steps = int(agent.num_timesteps)
                elapsed = perf_counter() - start
                agent.save(d / "agent.zip")
                loaded = (DQN if name == "DQN" else PPO).load(d / "agent.zip", device="cpu")
                probe = env.reset(seed=seed)[0]
                assert model_action(agent, probe) == model_action(loaded, probe)

                def act(obs, loaded=loaded):
                    return model_action(loaded, obs)
            else:
                if name in ("Q-Learning", "SARSA"):
                    cfg = read(Path("configs/training_duration.json"))
                    agent = train_tabular(
                        env,
                        tr,
                        algorithm="q_learning" if name == "Q-Learning" else "sarsa",
                        episodes=1000,
                        bins=5,
                        seed=seed,
                        **cfg["training_options"],
                    )
                    joblib.dump(agent, d / "agent.joblib")
                    agent = joblib.load(d / "agent.joblib")
                elif name == "Fixed setpoint":
                    from data_centre_rl.baselines import FixedPolicy

                    agent = FixedPolicy(target=20.0)
                elif name == "Rule-based":
                    agent = RuleBasedPolicy()
                else:
                    agent = ThresholdPolicy()
                steps = sum(i["steps"] for i in env.exposure.values())
                elapsed = perf_counter() - start if name in ("Q-Learning", "SARSA") else 0
                act = agent.predict
            start = perf_counter()
            result = evaluate_policy(
                ev, act, episodes_per_scenario=3, seed=seed, return_trajectories=True
            )
            evtime = perf_counter() - start
            assert len(result.scenario_metrics) == len(ev.scenarios) * 3
            result.scenario_metrics.to_csv(d / "episodes.csv", index=False)
            result.trajectories.to_csv(d / "steps.csv.gz", index=False)
            save(
                done,
                {
                    "fold": fold,
                    "controller": name,
                    "seed": seed,
                    "transitions": steps,
                    "training_episodes": sum(i["episodes"] for i in env.exposure.values()),
                    "optimizer_updates": updates,
                    "training_seconds": elapsed,
                    "evaluation_seconds": evtime,
                    "infeasible": ev.infeasible,
                    "bounds": list(bounds),
                    "terminal_coefficient": opts["termination_penalty_per_step"],
                    "hashes": {f.name: sha(f) for f in d.iterdir() if f.is_file() and f != done},
                },
            )
            print(mode, fold, name, seed, steps, round(elapsed, 2), flush=True)


def main(mode):
    torch.set_num_threads(1)
    if mode != "final":
        sys.addaudithook(guard)
    data, _ = develop()
    if mode == "final":
        from deadline_final import run_final

        return run_final(data)
    if mode == "smoke":
        tr, va, _ = duration_split(data, next(iter(GROUPED_FOLDS)))
        execute(tr, va, "Duration-V2-1", mode, ["DQN", "PPO"], [42], 1024)
        return
    freeze = ROOT / "development.json"
    if not freeze.exists():
        t = sum(read(p)["training_seconds"] for p in (ROOT / "smoke").rglob("complete.json"))
        estimated = t / 1024 * 50000 * 12
        budget = min(50000, int(7200 * 0.8 / (t / 1024 * 12)) // 256 * 256)
        assert budget >= 1024
        save(
            freeze,
            {
                "budget": budget,
                "projected_training_seconds": estimated * budget / 50000,
                "torch_threads": 1,
                "seeds": [42, 43, 44],
                "models": ["DQN", "PPO"],
                "configs": "existing train_dqn and train_ppo defaults",
                "fixed_target_c": 20,
            },
        )
    for fold in GROUPED_FOLDS:
        tr, va, _ = duration_split(data, fold)
        execute(
            tr,
            va,
            fold,
            mode,
            ["DQN", "PPO", "Fixed setpoint"],
            [42, 43, 44],
            read(freeze)["budget"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "development", "final"])
    main(parser.parse_args().mode)
