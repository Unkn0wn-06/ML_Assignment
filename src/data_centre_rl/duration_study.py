"""Single-run configuration adapter for the duration study. No batch or automatic training."""

import json

import pandas as pd

from . import experiment_store as store
from .experiments import prepare_experiment, run_controller
from .scenario_splits import DURATION_FOLDS, FINAL_SCENARIOS
from .training import epsilon_schedule
from .training_history import HISTORY_SCHEMA

CONFIG = store.ROOT / "configs/training_duration.json"


def load_config(path=CONFIG):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_fold(data, config, fold, variant):
    """Call once per fold and variant; share this context across budgets and agent seeds."""
    if fold not in config["folds"] or fold not in DURATION_FOLDS:
        raise ValueError("Select a development fold from the study configuration")
    return prepare_experiment(
        data,
        split_name=fold,
        variant=variant,
        trees=config["estimators"],
        seed=config["surrogate_seed"],
    )


BASELINES = ("Rule-based", "Rule-based (no hysteresis)")


def run_setting(
    context,
    config,
    *,
    controller,
    episodes,
    seed,
    schedule=None,
    optional=False,
    pilot=False,
    identity=None,
):
    """Execute one selected setting and persist its resolved inputs and measured results."""
    budgets = config["episode_budgets"] + (config["optional_episode_budgets"] if optional else [])
    baseline = controller in BASELINES
    if pilot:
        budgets = [*budgets, 20]
    if (episodes not in ([0] if baseline else budgets)) or seed not in config["agent_seeds"]:
        raise ValueError("Select an enabled episode budget and agent seed")
    if not baseline and controller not in {"Q-Learning", "SARSA"}:
        raise ValueError("Duration experiments support Q-Learning and SARSA")
    if (
        context.split_name not in DURATION_FOLDS
        or context.split_name not in config["folds"]
        or context.model.random_state != config["surrogate_seed"]
        or context.model.n_estimators != config["estimators"]
    ):
        raise ValueError("Prepare a compatible context using prepare_fold")
    mode = config["primary_schedule"] if schedule is None else schedule
    opts = config["training_options"] | {"decay_mode": mode, "monitoring": config.get("monitoring")}
    curve = (
        None
        if baseline
        else epsilon_schedule(
            episodes,
            **{
                k: opts[k]
                for k in (
                    "epsilon_start",
                    "epsilon_end",
                    "decay_fraction",
                    "decay_mode",
                    "fixed_decay_episodes",
                )
            },
        )
    )
    settings = config["controller_options"] | {
        "variant": context.model.variant,
        "trees": context.model.n_estimators,
        "model_seed": context.model.random_state,
        "folds": [context.split_name],
        "seeds": [seed],
        "controllers": [controller],
        "tabular_episodes": episodes,
        "run_identity": identity,
        "training_options": {} if baseline else opts,
        "first_training_epsilon": curve[0] if curve else None,
        "last_training_epsilon": curve[-1] if curve else None,
        "training_scenarios": sorted(context.training_data.scenario.unique()),
        "validation_scenarios": sorted(context.held_out_scenarios),
        "reserved_final_scenarios": sorted(FINAL_SCENARIOS),
        "training_fingerprint": store.fingerprint(context.training_data),
        "validation_fingerprint": store.fingerprint(context.evaluation_data),
    }
    folder = store.create(
        f"{context.split_name} {controller} {episodes} {mode} seed {seed}", settings
    )
    with store.track_failures(folder):
        result = run_controller(
            context,
            controller=controller,
            tabular_episodes=episodes,
            seed=seed,
            deep_timesteps=0,
            training_options=opts,
            **config["controller_options"],
        )
        settings.update(
            result.environment_settings,
            encoder=None if baseline else type(result.agent.discretizer).__name__,
            training_seconds=result.training_seconds,
        )
        if "visited_pairs" in result.learning_curve:
            last = result.learning_curve.iloc[-1]
            settings.update(
                history_schema=HISTORY_SCHEMA,
                training_seconds=result.training_seconds,
                final_coverage={
                    key: int(last[key])
                    for key in ("visited_states", "visited_pairs", "trusted_pairs")
                },
                cumulative_steps=int(last.cumulative_steps),
            )
        if identity and not baseline:
            store.save_model(folder, "agent", result.agent)
        store.save_controller(folder, result, context.split_name, seed)
        store.table(folder, "source", context.evaluation_data)
        store.table(
            folder,
            "allocation",
            pd.DataFrame(
                [
                    {"scenario": s, "partition": part}
                    for part, key in [
                        ("Train", "training_scenarios"),
                        ("Validation", "validation_scenarios"),
                    ]
                    for s in settings[key]
                ]
            ),
        )
        store.update(folder, settings=settings, status="complete", completed=store.now())
    return folder
