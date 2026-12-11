"""Allocation and saved-result browser for mixed balanced validation."""

from pathlib import Path

import pandas as pd
import streamlit as st

from data_centre_rl.scenario_splits import CONFIGURATIONS, SCENARIOS, allocation


def allocation_panel(data, fold, scope, variant, data_directory, autosave=True, experiment_name=""):
    if set(data.scenario) != SCENARIOS:
        st.info("Use all sixteen AAU scenarios for mixed balanced validation.")
        return
    with st.expander("Balanced allocation and validation results", expanded=True):
        allocation_rows = allocation(data)
        current = allocation_rows[allocation_rows.experiment == fold]
        grid = current.pivot(
            index="configuration", columns="load_fraction", values="partition"
        ).reindex(CONFIGURATIONS)
        grid.columns = [f"{v:.0%}" for v in grid.columns]
        st.dataframe(
            grid.style.map(
                lambda value: (
                    "background-color: #16513c" if value == "Train" else "background-color: #224778"
                )
            )
        )
        totals = current.groupby("partition").observations.sum()
        st.caption(
            f"{fold} · {totals['Train']:,} training observations · {totals['Test']:,} testing observations. Every row and column contributes three training scenarios and one test scenario."
        )
        st.download_button(
            "Export all 24 allocations",
            allocation_rows.to_csv(index=False),
            "balanced_allocations.csv",
        )
        if scope != "Selected combination":
            mode = "four" if scope == "Balanced four-fold validation" else "all"
            from data_centre_rl.transition_model import VARIANTS

            variant_arg = ["levels", "deltas", "monotone"][VARIANTS.index(variant)]
            st.caption(
                "Run experiment uses the displayed combination for the interactive viewer. Batch validation uses the budgets and seeds in configs/balanced_experiments.json."
            )
            if mode == "four":
                confirmed = st.checkbox("Confirm four-fold pilot execution")
                if st.button("Run or resume four-fold pilot", disabled=not confirmed):
                    from scripts.run_balanced_experiments import main

                    with st.spinner("Running matched controllers across four folds"):
                        main(
                            [
                                "--mode",
                                "four",
                                "--budget",
                                "pilot",
                                "--variant",
                                variant_arg,
                                "--data-dir",
                                data_directory,
                                *(
                                    ["--experiment-name", experiment_name]
                                    if experiment_name
                                    else []
                                ),
                                *([] if autosave else ["--no-save"]),
                            ]
                        )
            else:
                st.info(
                    "Comprehensive plan: 24 combinations × 4 learned policies × 5 seeds = 480 training runs per simulator. Full execution requires separate approval."
                )
        root = Path("artifacts/balanced_experiments")
        runs = sorted(p.parent for p in root.glob("*/scenario_results.csv"))
        if runs:
            folder = st.selectbox("Saved validation run", runs, format_func=lambda p: p.name)
            frame = pd.read_csv(folder / "scenario_results.csv")
            ids = st.multiselect(
                "Compare experiments",
                sorted(frame.experiment.unique()),
                default=sorted(frame.experiment.unique()),
            )
            view = frame.loc[frame.experiment.isin(ids)]
            st.dataframe(view, hide_index=True)
            if not view.empty:
                units = view.groupby(["controller", "seed", "scenario"])[
                    ["mean_p_dc", "any_violation", "violating_step_share"]
                ].mean()
                seed_means = units.groupby(["controller", "seed"]).mean()
                st.caption(
                    "Each scenario has equal weight. Spread is the sample standard deviation across available seeds."
                )
                st.dataframe(seed_means.groupby("controller").agg(["mean", "std"]))
            st.download_button(
                "Export selected scenario results",
                view.to_csv(index=False),
                "balanced_scenario_results.csv",
            )
