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
    next(w for w in app.text_input if w.label == "AAU data folder").set_value(str(tmp_path))
    next(w for w in app.multiselect if w.label == "Controllers").set_value(["Rule-based"])
    next(x for x in app.checkbox if x.label == "Confirm research execution").check()
    next(x for x in app.checkbox if x.label == "Automatically save experiment results").uncheck()
    next(x for x in app.button if x.label == "Run experiment").click().run()
    assert not app.exception and not app.error
    assert app.session_state["infeasible"] == ["WallTest_100percent"]
    assert len(app.radio(key="active_page").options) == 7
    next(x for x in app.button if x.label == "Clear results").click().run()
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
    next(w for w in app.text_input if w.label == "AAU data folder").set_value(str(tmp_path)).run()
    assert (
        next(w for w in app.selectbox if w.label == "Evaluation split").value
        == "Mixed Balanced Scenarios"
    )
    for mode, count in [
        ("Comprehensive balanced validation", 24),
        ("Balanced four-fold validation", 4),
    ]:
        next(w for w in app.selectbox if w.label == "Balanced validation mode").set_value(
            mode
        ).run()
        assert (
            len(
                next(
                    w for w in app.selectbox if w.label == "Combination for allocation and replay"
                ).options
            )
            == count
        )
        assert "controller_results" not in app.session_state and not app.exception
    next(w for w in app.multiselect if w.label == "Controllers").set_value(["Rule-based"])
    next(x for x in app.checkbox if x.label == "Confirm research execution").check()
    next(x for x in app.checkbox if x.label == "Automatically save experiment results").uncheck()
    next(x for x in app.button if x.label == "Run experiment").click().run()
    assert not app.exception and not app.error
    ctx = app.session_state["context"]
    assert len(ctx.held_out_scenarios) == 4 and ctx.training_data.scenario.nunique() == 12
