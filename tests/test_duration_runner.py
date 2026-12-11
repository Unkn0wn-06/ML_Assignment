import importlib.util
import json

import pandas as pd
import pytest

from data_centre_rl import duration_study as study
from data_centre_rl import experiment_store as store
from data_centre_rl.scenario_splits import FINAL_SCENARIOS, SCENARIOS

spec = importlib.util.spec_from_file_location(
    "duration_cli", store.ROOT / "scripts/run_training_duration.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def grid(sample_data):
    parts = []
    for s in sorted(SCENARIOS):
        config, load = s.split("Test_")
        # Distinct synthetic targets model independent scenarios for the success path.
        parts.append(
            sample_data.iloc[:8].assign(
                scenario=s, configuration=config, load_fraction=int(load[:-7]) / 100
            )
        )
        parts[-1][["Outlet Avg Temp", "Cooling Return Average"]] += len(parts) * 0.01
    return pd.concat(parts, ignore_index=True)


def test_dry_manifest(grid, tmp_path, monkeypatch):
    args = cli.parser().parse_args(["--dry-run", "--output", str(tmp_path)])
    monkeypatch.setattr(study, "prepare_fold", lambda *a: pytest.fail("dry run fitted a model"))
    job = cli.execute(args, grid, study.load_config())
    manifest = json.loads((job / "manifest.json").read_bytes())
    p = manifest["plan"]
    assert (p["rl_runs"], p["baselines"], p["surrogate_groups"], p["max_training_steps"]) == (
        360,
        72,
        12,
        31680000,
    )
    rows = manifest["runs"]
    assert len({r["id"] for r in rows}) == 432
    for r in rows:
        assert len(r["train_scenarios"]) == 9 and len(r["validation_scenarios"]) == 3
        assert not FINAL_SCENARIOS.intersection(r["train_scenarios"] + r["validation_scenarios"])
    args.budgets = [10000]
    with pytest.raises(ValueError):
        cli.plan(grid, study.load_config(), args)
    args.optional = True
    assert cli.plan(grid, study.load_config(), args)
    args.budgets = [300]
    args.schedules = ["fixed", "proportional"]
    assert len(cli.plan(grid, study.load_config(), args)) == 144
    args.budgets = [20]
    with pytest.raises(ValueError):
        cli.plan(grid, study.load_config(), args)


def test_matched_service_and_safety():
    from data_centre_rl.duration_results import metrics

    rows = pd.DataFrame(
        {
            "scenario": ["A", "A"],
            "episode": [0, 1],
            "seed": [42, 42],
            "start_row": [1, 9],
            "horizon": [4, 4],
            "steps": [4, 1],
            "mean_p_dc": [2.0, 1.0],
            "mean_pue": [2.0, 2.0],
            "any_violation": [False, True],
            "violation_count": [0, 1],
            "violating_step_share": [0.0, 1.0],
            "mean_outlet_temperature": [25.0, 31.0],
            "max_outlet_temperature": [26.0, 31.0],
            "switching_rate": [0.0, 0.0],
            "end_reason": ["horizon", "violation"],
            "return_per_step": [-3.0, -10.0],
        }
    )
    base = rows.assign(
        steps=4, mean_p_dc=2.0, any_violation=False, violation_count=0, end_reason="horizon"
    )
    result = metrics(rows, base, 2, 10)
    assert result["matched_full_episodes"] == 1 and result["matched_full_saving_pct"] == 0
    assert (
        result["pooled_violating_step_pct"] == 20
        and result["mean_episode_violating_step_pct"] == 50
    )
    assert result["power_saving_pct"] == 25 and not result["benchmark_met"]
    assert result["early_thermal_episodes"] == 1 and result["completion_pct"] == 50
    with pytest.raises(ValueError, match="starts differ"):
        metrics(rows, base.assign(start_row=[2, 9]), 2, 10)


def test_grouped_preflight_and_resume_isolation(grid, tmp_path, monkeypatch):
    from data_centre_rl.duration_integrity import KNOWN_GROUPS, audit_partitions
    from data_centre_rl.scenario_splits import GROUPED_FOLDS

    plate50, plate75 = KNOWN_GROUPS[0]
    for column in ("Outlet Avg Temp", "Cooling Return Average"):
        grid.loc[grid.scenario == plate75, column] = grid.loc[
            grid.scenario == plate50, column
        ].values
    audit = audit_partitions(grid, list(GROUPED_FOLDS))
    assert not audit["conflicts"]
    targets = [m for m in audit["matches"] if m["targets"]]
    assert len(targets) == 1 and targets[0]["pair"] == [plate50, plate75]
    assert set(targets[0]["targets"]) == {"Outlet Avg Temp", "Cooling Return Average"}
    assert any(m["inputs"] and not m["targets"] for m in audit["matches"])
    args = cli.parser().parse_args(["--execute", "--output", str(tmp_path)])
    cfg = study.load_config()
    cfg["folds"] = ["Duration-1"]
    monkeypatch.setattr(study, "prepare_fold", lambda *args: pytest.fail("fitted before audit"))
    with pytest.raises(ValueError, match="Cross-partition"):
        cli.execute(args, grid, cfg)
    old = cli.plan(grid, cfg, args)
    new = cli.plan(grid, study.load_config(), args)
    assert {s["id"] for s in old}.isdisjoint(s["id"] for s in new)


def test_grouped_development_inventory(grid):
    from data_centre_rl.duration_integrity import KNOWN_GROUPS
    from data_centre_rl.scenario_splits import DEVELOPMENT_SCENARIOS, GROUPED_FOLDS, duration_split

    expanded = pd.concat([grid] * 90, ignore_index=True)
    validation = []
    for fold in GROUPED_FOLDS:
        train, valid, names = duration_split(expanded, fold)
        assert (len(train), len(valid)) == (6480, 2160)
        assert {0.25, 0.5, 0.75} == set(valid.load_fraction)
        assert not set(train.scenario).intersection(names)
        assert set(train.scenario) | names == DEVELOPMENT_SCENARIOS
        assert all(len(names.intersection(pair)) != 1 for pair in KNOWN_GROUPS)
        validation.extend(names)
    assert sorted(validation) == sorted(DEVELOPMENT_SCENARIOS)


def test_resume_and_failure(grid, tmp_path, monkeypatch):
    monkeypatch.setenv("COOLING_RL_LIBRARY", str(tmp_path / "library"))
    args = cli.parser().parse_args(
        [
            "--execute",
            "--pilot",
            "--variants",
            "levels",
            "--folds",
            "Duration-V2-1",
            "--seeds",
            "42",
            "--budgets",
            "20",
            "--output",
            str(tmp_path / "jobs"),
        ]
    )
    cfg = study.load_config()
    cfg["estimators"] = 2
    cfg["controller_options"].update(horizon=3, episodes_per_scenario=1)
    from data_centre_rl.tabular import TabularAgent

    created = []
    init = TabularAgent.__init__

    def observe_init(agent, *a, **kw):
        init(agent, *a, **kw)
        assert not agent.q_values and not agent.visits
        created.append(agent)

    monkeypatch.setattr(TabularAgent, "__init__", observe_init)
    real = study.run_setting
    fail = True
    contexts = []

    def sometimes(ctx, config, **kwargs):
        contexts.append(ctx)
        if fail and kwargs["controller"] == "SARSA":
            raise RuntimeError("synthetic interruption")
        return real(ctx, config, **kwargs)

    monkeypatch.setattr(study, "run_setting", sometimes)
    with pytest.raises(RuntimeError, match="Some runs failed"):
        cli.execute(args, grid, cfg)
    assert len(contexts) == 4 and len({id(c) for c in contexts}) == 1
    fail = False
    args.resume = True
    job = cli.execute(args, grid, cfg)
    assert len(contexts) == 5
    rows = pd.read_csv(job / "run_summary.csv")
    assert len(rows) == 4 and (rows.matched_full_episodes == 3).all()
    assert len(pd.read_csv(job / "scenario_summary.csv")) == 12
    complete = cli.execute(args, grid, cfg)
    assert json.loads((complete / "execution.json").read_bytes())["executed"] == 0
    agent = store.record(rows.loc[rows.algorithm == "SARSA", "artifact"].item())
    (agent / "checkpoint_agent.joblib").write_bytes(b"damaged synthetic checkpoint")
    cli.execute(args, grid, cfg)
    assert len(contexts) == 6
    assert len({id(agent) for agent in created}) == 3
    other = grid.copy()
    other.loc[other.scenario == "BaselineTest_25percent", "P_DC"] += 0.01
    assert not cli.history(args.output, cli.plan(other, cfg, args))
