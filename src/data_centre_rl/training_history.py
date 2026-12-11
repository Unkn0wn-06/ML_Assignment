"""Optional episode summaries and read-only policy probes for tabular training."""

import itertools
from copy import copy
from time import perf_counter

import numpy as np
import pandas as pd

from .data import STATE_COLUMNS
from .tabular import SafetyStateEncoder

HISTORY_SCHEMA = 1
SMOOTH = (
    "episode_total_reward",
    "average_reward_per_step",
    "mean_p_dc_kw",
    "any_violation",
    "violating_step_pct",
    "switching_rate",
    "trusted_pair_coverage_pct",
)
PENALTIES = (
    "energy_penalty",
    "pue_penalty",
    "temperature_penalty",
    "switching_penalty",
    "termination_penalty",
)


def add_moving_averages(history, windows):
    """Use full trailing windows from one training run; preserve all raw columns."""
    result = history.copy()
    for window in windows:
        if type(window) is not int or window < 1:
            raise ValueError("Moving-average windows must be positive integers")
        for column in SMOOTH:
            if column in history:
                result[f"{column}_ma{window}"] = history[column].rolling(window).mean()
    return result


def fixed_states(training, encoder):
    """Encode consecutive measured rows and enumerate possible previous-action contexts."""
    states = set()
    for _, group in training.sort_values(["scenario", "time"]).groupby("scenario", sort=False):
        previous = None
        for obs in group[STATE_COLUMNS].to_numpy(dtype=np.float32):
            if isinstance(encoder, SafetyStateEncoder):
                for action in (1,) if previous is None else (0, 1, 2):
                    states.add(encoder.transform(obs, previous, action))
            else:
                states.add(encoder.transform(obs))
            previous = obs
    return tuple(sorted(states))


def greedy_probe(agent, states):
    # choose(explore=False) reads learned values but writes its explanation and fallback flag.
    # A separate policy object keeps those side effects away from the learner.
    reader = copy(agent)
    reader.q_values = {s: agent.q_values.get(s) for s in states}
    actions = []
    fallbacks = 0
    for state in states:
        actions.append(reader.choose(state, explore=False))
        fallbacks += int(reader.fallback)
    return np.asarray(actions), fallbacks


class TrainingMonitor:
    def __init__(self, training, agent, *, probe_interval, moving_windows, step_minutes=None):
        self.step_minutes = None
        if step_minutes is not None:
            if not np.isfinite(step_minutes) or step_minutes <= 0:
                raise ValueError("step_minutes must be finite and positive")
            intervals = (
                training.sort_values(["scenario", "time"]).groupby("scenario").time.diff().dropna()
            )
            if not intervals.empty and intervals.eq(step_minutes).all():
                self.step_minutes = step_minutes
        if type(probe_interval) is not int or probe_interval < 0:
            raise ValueError("probe_interval must be a non-negative integer")
        self.windows = tuple(moving_windows)
        add_moving_averages(pd.DataFrame(), self.windows)
        self.interval = probe_interval
        self.states = fixed_states(training, agent.discretizer) if probe_interval else ()
        self.previous_policy = None
        self.probes = []
        self.steps = self.pairs = self.trusted = self.state_count = 0
        self.state_capacity = (
            162
            if isinstance(agent.discretizer, SafetyStateEncoder)
            else agent.discretizer.bins ** len(STATE_COLUMNS)
        )
        self.started = perf_counter()

    def begin_episode(self):
        self.episode_started = perf_counter()
        self.rows = []
        self.old_pairs = self.pairs

    def transition(self, action, reward, info, visits, threshold):
        self.rows.append((action, reward, info))
        self.pairs += int(visits == 1)
        self.trusted += int(visits == threshold)

    def finish_episode(self, agent, episode, total_episodes, horizon, terminated, algorithm, seed):
        if not self.rows:
            raise ValueError("An episode history row requires at least one executed step")
        actions, rewards, infos = zip(*self.rows, strict=True)
        n = len(actions)
        self.steps += n
        states = len(agent.visits)
        switches = sum(a != b for a, b in itertools.pairwise(actions))
        outlets = [i["outlet_temperature"] for i in infos]
        supplies = [i["proposed_supply"] for i in infos]
        violations = sum(i["violation"] > 0 for i in infos)
        serious = sum(i["terminated_serious"] for i in infos)
        total_reward = sum(rewards)
        full = n == horizon
        result = {
            "episode": episode,
            "algorithm": algorithm,
            "seed": seed,
            "epsilon": agent.epsilon,
            "steps": n,
            "cumulative_steps": self.steps,
            "episode_total_reward": total_reward,
            "average_reward_per_step": total_reward / n,
            "discounted_return": sum(agent.gamma**j * r for j, r in enumerate(rewards)),
            "mean_p_dc_kw": sum(i["P_DC"] for i in infos) / n,
            "mean_pue": sum(i["PUE"] for i in infos) / n,
            "mean_outlet_c": sum(outlets) / n,
            "min_outlet_c": min(outlets),
            "max_outlet_c": max(outlets),
            "mean_supply_c": sum(supplies) / n,
            "min_supply_c": min(supplies),
            "max_supply_c": max(supplies),
            "violating_steps": violations,
            "violating_step_pct": 100 * violations / n,
            "any_violation": bool(violations),
            "serious_steps": serious,
            "early_termination": bool(terminated and not full),
            "end_reason": ("violation" if terminated else "horizon" if full else "data_end"),
            "completed_horizon": full,
            "switches": switches,
            "switching_rate": switches / max(1, n - 1),
            **{f"action_{a}_share": actions.count(a) / n for a in (0, 1, 2)},
            **{f"total_{k}": sum(i[k] for i in infos) for k in PENALTIES},
            "visited_states": states,
            "visited_pairs": self.pairs,
            "trusted_pairs": self.trusted,
            "new_states": states - self.state_count,
            "new_pairs": self.pairs - self.old_pairs,
            "state_coverage_pct": 100 * states / self.state_capacity,
            "pair_coverage_pct": 100 * self.pairs / (3 * self.state_capacity),
            "trusted_pair_coverage_pct": 100 * self.trusted / (3 * self.state_capacity),
        }
        if self.step_minutes is not None:
            result["estimated_energy_kwh"] = result["mean_p_dc_kw"] * n * self.step_minutes / 60
        self.state_count = states
        if self.states and (episode % self.interval == 0 or episode == total_episodes):
            self.checkpoint(agent, episode, algorithm, seed)
        now = perf_counter()
        result.update(
            episode_seconds=now - self.episode_started,
            cumulative_training_seconds=now - self.started,
        )
        return result

    def checkpoint(self, agent, episode, algorithm, seed):
        policy, fallback = greedy_probe(agent, self.states)
        self.probes.append(
            {
                "episode": episode,
                "algorithm": algorithm,
                "seed": seed,
                "probe_states": len(policy),
                "trusted_states": len(policy) - fallback,
                "fallback_count": fallback,
                "fallback_pct": 100 * fallback / len(policy),
                "action_changed_pct": None
                if self.previous_policy is None
                else 100 * float(np.mean(policy != self.previous_policy)),
            }
        )
        self.previous_policy = policy
