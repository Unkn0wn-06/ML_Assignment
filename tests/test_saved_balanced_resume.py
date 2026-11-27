"""A resumed validation reuses checkpointed runs even after a process restart."""

import importlib.util
from pathlib import Path

from data_centre_rl import experiment_store as store
from data_centre_rl.scenario_splits import SCENARIOS


def test_balanced_runner_resumes_saved_run(sample_data, tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "balanced_runner", root / "scripts/run_balanced_experiments.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setenv("COOLING_RL_LIBRARY", str(tmp_path / "library"))
    data = tmp_path / "source"
    data.mkdir()
    for name in SCENARIOS:
        sample_data.iloc[:8].to_csv(data / (name + ".csv"), index=False)
    args = [
        "--data-dir",
        str(data),
        "--output",
        str(tmp_path / "batch"),
        "--controllers",
        "Rule-based",
    ]
    output = runner.main(args)
    folder = next(store.library().iterdir())
    original = store.combined(folder, "replay")
    assert not original.empty and store.meta(folder)["status"] == "complete"

    def forbidden(*args, **kwargs):
        raise AssertionError("Resuming finished runs must not fit a model")

    monkeypatch.setattr(runner, "prepare_experiment", forbidden)
    monkeypatch.setattr(runner, "run_controller", forbidden)
    assert runner.main(args) == output
    assert list(store.library().iterdir()) == [folder]
    assert original.equals(store.combined(folder, "replay"))
