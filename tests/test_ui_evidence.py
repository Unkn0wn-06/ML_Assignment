from pathlib import Path

import pandas as pd
import pytest

from ui.evidence import verified_csv
from ui.room3d import matched_peer


def test_peer_accepts_shorter_trace_and_rejects_ambiguous_or_incompatible_rows():
    primary = pd.DataFrame(
        {
            "controller": "DQN",
            "experiment": "fold",
            "seed": 42,
            "scenario": "Plate",
            "episode": 0,
            "start_row": 10,
            "horizon": 50,
            "step": [1, 2, 3],
            "Inlet Temp Avg": [25, 26, 27],
            "P_IT": [1.0, 2.0, 3.0],
        }
    )
    other = primary.iloc[:2].assign(controller="SARSA")
    assert matched_peer(primary, other).step.tolist() == [1, 2]
    for invalid in [
        other.assign(controller="DQN"),
        pd.concat([other, other]),
        other.assign(horizon=49),
        other.assign(experiment="other"),
        other.assign(P_IT=5.0),
        other.assign(start_row=11),
    ]:
        assert matched_peer(primary, invalid) is None


def test_checksum_mismatch_refuses_replay(tmp_path):
    path = tmp_path / "steps.csv"
    path.write_text("step\n1\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verified_csv(path, "invalid", path.stat().st_mtime_ns, path.stat().st_size)


def test_navigation_never_trains_or_refits(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from data_centre_rl import experiments, transition_model
    from ui.evidence import PAGES

    def forbidden(*args, **kwargs):
        pytest.fail("Read-only navigation invoked training or fitting")

    monkeypatch.setattr(experiments, "run_controller", forbidden)
    monkeypatch.setattr(transition_model.TransitionModel, "fit", forbidden)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60
    ).run()
    for page in PAGES:
        app.radio(key="active_page").set_value(page).run()
        assert not app.exception
        if page == "Compare":
            for partition, expected in [
                ("Development · four V2 folds", 84),
                ("Final · 100% IT load", 21),
            ]:
                next(w for w in app.selectbox if w.label == "Evaluation partition").set_value(
                    partition
                ).run()
                assert (
                    next(w for w in app.metric if w.label == "Matched runs").value
                    == f"{expected} / {expected}"
                )
            next(w for w in app.multiselect if w.label == "Controllers to compare").set_value(
                ["DQN"]
            ).run()
            assert next(w for w in app.metric if w.label == "Matched runs").value == "3 / 21"
