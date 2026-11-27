from pathlib import Path

import pytest


def test_real_widgets_with_synthetic_scenarios(sample_data, tmp_path):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    root = Path(__file__).resolve().parents[1]
    for scenario, frame in sample_data.groupby("scenario"):
        frame = frame.copy()
        if scenario.startswith("Wall"):
            frame["Outlet Avg Temp"] = 31
        frame.to_csv(tmp_path / f"{scenario}.csv", index=False)
    app = app_test.from_file(str(root / "app.py"), default_timeout=60).run()
    app.sidebar.text_input[0].set_value(str(tmp_path))
    app.sidebar.multiselect[0].set_value(["Rule-based"])
    app.sidebar.button[0].click().run()
    assert not app.exception and not app.error
    assert app.session_state["infeasible"] == ["WallTest_100percent"]
    assert len(app.tabs) == 4
    app.sidebar.button[1].click().run()
    assert "controller_results" not in app.session_state


def test_balanced_modes_preview_without_training(sample_data, tmp_path):
    from data_centre_rl.scenario_splits import SCENARIOS

    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    template = sample_data[sample_data.configuration == "Baseline"]
    for name in SCENARIOS:
        template.to_csv(tmp_path / (name + ".csv"), index=False)
    app = app_test.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60
    ).run()
    app.sidebar.text_input[0].set_value(str(tmp_path)).run()
    assert app.sidebar.selectbox[0].value == "Mixed Balanced Scenarios"
    for mode, count in [
        ("Comprehensive balanced validation", 24),
        ("Balanced four-fold validation", 4),
    ]:
        app.sidebar.selectbox[1].set_value(mode).run()
        assert len(app.sidebar.selectbox[2].options) == count
        assert "controller_results" not in app.session_state and not app.exception
    app.sidebar.multiselect[0].set_value(["Rule-based"])
    app.sidebar.button[0].click().run()
    assert not app.exception and not app.error
    ctx = app.session_state["context"]
    assert len(ctx.held_out_scenarios) == 4 and ctx.training_data.scenario.nunique() == 12
