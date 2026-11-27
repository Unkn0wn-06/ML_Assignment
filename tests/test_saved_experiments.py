import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from data_centre_rl import experiment_store as store


@pytest.fixture
def root(monkeypatch, tmp_path):
    monkeypatch.setenv("COOLING_RL_LIBRARY", str(tmp_path / "library"))
    return store.library()


def test_persist_status_and_portability(root, monkeypatch, tmp_path):
    a = store.create("Same", {})
    b = store.create("Same", {})
    assert a != b and store.meta(b)["status"] == "interrupted"
    value = 1.0000000000000002
    store.table(a, "episodes", pd.DataFrame({"mean_p_dc": [value]}))
    store.update(a, status="complete", completed=store.now())
    store.atomic(a / "checkpoint_agent.joblib", b"opaque")
    package = store.archive(a)
    with pytest.raises(ValueError, match="already exists"):
        store.restore_package(package)
    monkeypatch.setenv("COOLING_RL_LIBRARY", str(tmp_path / "clean"))
    dest = store.restore_package(package)
    assert store.meta(dest) == store.meta(a)
    assert store.table(dest, "episodes").mean_p_dc[0] == value
    assert not list(dest.glob("*.joblib"))
    with pytest.raises(ValueError, match="Explicit trust"):
        store.load_trusted_checkpoint(dest.name, "checkpoint_agent.joblib")
    with pytest.raises(RuntimeError), store.track_failures(b):
        raise RuntimeError("evaluation failed")
    assert store.meta(b)["status"] == "failed"
    assert store.combined(dest, "replay").empty
    assert (
        "checkpoint_agent.joblib" in zipfile.ZipFile(io.BytesIO(store.archive(a, True))).namelist()
    )


@pytest.mark.parametrize("change", ["../unsafe.csv", "schema", "checksum", "missing"])
def test_invalid_package(root, change):
    a = store.create("Original", {})
    stream = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(store.archive(a))) as original,
        zipfile.ZipFile(stream, "w") as z,
    ):
        manifest = json.loads(original.read("package.json"))
        body = original.read("metadata.json")
        if change == "schema":
            manifest["schema"] = 100
        elif change == "checksum":
            body += b" "
        elif change == "../unsafe.csv":
            manifest["files"][change] = "bad"
            z.writestr(change, b"bad")
        if change != "missing":
            z.writestr("metadata.json", body)
        z.writestr("package.json", json.dumps(manifest))
    with pytest.raises(ValueError):
        store.restore_package(stream.getvalue())


def test_presentation_restart_without_fitting(root, monkeypatch, sample_data):
    from streamlit.testing.v1 import AppTest

    from data_centre_rl import experiments, transition_model

    ctx = experiments.prepare_experiment(sample_data, split_name="All scenarios", trees=2, seed=42)
    run = experiments.run_controller(
        ctx,
        controller="Rule-based",
        outlet_limit=29,
        horizon=3,
        episodes_per_scenario=1,
        seed=42,
        tabular_episodes=1,
        deep_timesteps=5,
    )
    folder = store.create("Demo", {})
    store.table(folder, "source", sample_data)
    store.save_controller(folder, run, "All scenarios", 42)
    saved = store.finished_controller(folder, "All scenarios", 42, "Rule-based")
    assert saved.trajectories.step.tolist() == run.trajectories.step.tolist()

    def forbidden(*args, **kwargs):
        raise AssertionError("Saved view invoked a model")

    for owner, key in [
        (experiments, "run_controller"),
        (experiments, "prepare_experiment"),
        (transition_model.TransitionModel, "predict"),
        (transition_model.TransitionModel, "fit"),
    ]:
        monkeypatch.setattr(owner, key, forbidden)
    store.write_json(root / "presentation.json", {"enabled": True, "default": folder.name})
    for _ in range(2):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        assert not app.exception and not app.error
        assert any("Viewing saved experiment" in m.value for m in app.info)
        assert not any(b.label == "Run experiment" for b in app.button)
        next(r for r in app.radio if r.label == "Saved results").set_value("3D replay").run()
        assert not app.exception and not app.error
        assert any(s.label == "Replay episode" for s in app.selectbox)
