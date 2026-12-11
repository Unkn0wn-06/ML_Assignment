"""Read-only presentation views over local experiment tables."""

import json
import shutil
import zipfile
from datetime import date
from types import SimpleNamespace

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_centre_rl import experiment_store as store
from ui.charts import (
    action_distribution_chart,
    learning_curve_chart,
    paired_savings,
    replay_chart,
    scenario_heatmap,
)
from ui.room3d import matched_peer, render_room


def entries():
    items = []
    for path in store.library().glob("*/metadata.json"):
        try:
            items.append(store.meta(path.parent))
        except (ValueError, KeyError, OSError, TypeError) as error:
            st.warning(f"Cannot open {path.parent.name}: {error}")
    return items


def scores(folder):
    benchmark = store.table(folder, "benchmark")
    if not benchmark.empty:
        return benchmark
    eps = store.combined(folder, "episodes")
    if eps.empty:
        return pd.DataFrame()
    metrics = [
        "mean_p_dc",
        "mean_pue",
        "mean_cop",
        "any_violation",
        "violating_step_share",
        "mean_outlet_temperature",
        "max_outlet_temperature",
        "survival_fraction",
        "switching_rate",
        "return_per_step",
    ]
    grouped = eps.groupby(["controller", "scenario"])
    units = grouped[metrics].mean()
    units["violating_step_share"] = grouped.violation_count.sum() / grouped.steps.sum()
    result = units.groupby(level=0).mean()
    result["max_outlet_temperature"] = eps.groupby("controller").max_outlet_temperature.max()
    if "Rule-based" in result.index:
        base = result.loc["Rule-based"]
        result["power_saving_percent"] = 100 * (1 - result.mean_p_dc / base.mean_p_dc)
        result["benchmark_met"] = (
            (result.power_saving_percent >= 1)
            & (result.any_violation <= base.any_violation)
            & (result.violating_step_share <= base.violating_step_share)
        )
    return result.reset_index()


def replay_view(folder, eps, limit):
    traces = store.combined(folder, "replay")
    raw = store.table(folder, "source")
    if traces.empty or raw.empty:
        st.info("This experiment has no recorded replay. Its episode summaries remain available.")
        return
    fold = st.selectbox("Replay split", traces.experiment.unique())
    traces = traces[traces.experiment == fold]
    names = sorted(traces.controller.unique())
    name = st.selectbox("Replay controller", names)
    subset = traces[traces.controller == name]
    seed = st.selectbox("Replay seed", sorted(subset.seed.unique()))
    subset = subset[subset.seed == seed]
    scenario = st.selectbox("Replay scenario", sorted(subset.scenario.unique()))
    subset = subset[subset.scenario == scenario]
    episode = st.selectbox("Replay episode", sorted(subset.episode.unique()))
    replay = subset[subset.episode == episode].sort_values("step")
    rows = eps[(eps.experiment == fold) & (eps.seed == seed) & (eps.controller == name)].copy()
    if "configuration" not in rows:
        rows = rows.merge(raw[["scenario", "configuration"]].drop_duplicates(), on="scenario")
    outcome = rows[(rows.scenario == scenario) & (rows.episode == episode)].iloc[0]
    matches = traces[
        (traces.seed == seed)
        & (traces.scenario == scenario)
        & (traces.episode == episode)
        & (traces.start_row == outcome.start_row)
        & (traces.horizon == outcome.horizon)
        & (traces.controller != name)
    ]
    other = st.selectbox("Comparison controller", ["None", *sorted(matches.controller.unique())])
    results = {
        key: SimpleNamespace(trajectories=group) for key, group in traces.groupby("controller")
    }
    render_room(
        replay,
        matches[matches.controller == other].sort_values("step"),
        results,
        rows,
        raw,
        outcome,
        limit,
    )

    with st.expander("Episode time series"):
        peer = matched_peer(replay, matches[matches.controller == other])
        st.plotly_chart(replay_chart(replay, limit, peer))


def show_experiment(folder):
    info = store.meta(folder)
    st.sidebar.caption(f"Saved experiment · {info['name']} · {folder.name}")
    st.info(f"Viewing saved experiment — No retraining required · {info['name']} · {folder.name}")
    view = st.radio(
        "Saved results",
        ["Overview", "Compare controllers", "Diagnostics", "3D replay", "Source data"],
        horizontal=True,
    )
    cfg = info["settings"]
    if view == "Overview":
        summary = scores(folder)
        st.subheader(info["name"])
        st.caption(
            f"{info['status'].title()} · {cfg.get('variant', '')} · Seeds {cfg.get('seeds', [])}"
        )
        if "benchmark_met" in summary:
            winners = summary.loc[summary.benchmark_met, "controller"].tolist()
            st.write(
                "Joint energy and safety benchmark: "
                + (", ".join(winners) or "No controller met it.")
            )
        if not summary.empty:
            options = list(summary.controller)
            name = st.selectbox(
                "Overview controller",
                options,
                index=options.index("Rule-based") if "Rule-based" in options else 0,
            )
            row = summary[summary.controller == name].iloc[0]
            power, episodes, steps = st.columns(3)
            power.metric("Mean facility power", f"{row.mean_p_dc:.3f} kW")
            episodes.metric("Episodes over limit", f"{row.any_violation:.1%}")
            steps.metric("Steps over limit", f"{row.violating_step_share:.1%}")
            st.dataframe(summary, hide_index=True)
        else:
            st.info(
                "Controller scores unavailable. Open Diagnostics for recorded model validation."
            )
        with st.expander("Saved configuration and provenance"):
            st.json(info)
        with st.expander("Scenario allocations"):
            st.dataframe(store.table(folder, "allocation"))
    elif view == "Compare controllers":
        eps = store.combined(folder, "episodes")
        if eps.empty:
            st.info("Episode metrics unavailable.")
            return
        fold = st.selectbox("Comparison split", eps.experiment.unique())
        selected = eps[eps.experiment == fold]
        st.dataframe(scores(folder), hide_index=True)
        if "configuration" not in selected:
            source = store.table(folder, "source")
            if not source.empty:
                selected = selected.merge(
                    source[["scenario", "configuration", "load_fraction"]].drop_duplicates(),
                    on="scenario",
                )
        if "load_fraction" in selected:
            chart_name = st.selectbox(
                "Scenario heatmap controller", sorted(selected.controller.unique())
            )
            chart_data = selected[selected.controller == chart_name].assign(
                load_percent=lambda d: d.load_fraction * 100
            )
            allocations = store.table(folder, "allocation")
            if "experiment" in allocations:
                allocations = allocations[allocations.experiment == fold]
            held_out = (
                set(allocations.loc[allocations.partition == "Test", "scenario"])
                if "partition" in allocations
                else set()
            )
            st.plotly_chart(scenario_heatmap(chart_data, "mean_p_dc", held_out))
        if "Rule-based" in set(selected.controller):
            st.dataframe(paired_savings(selected))
        curves = store.combined(folder, "learning")
        if not curves.empty:
            st.plotly_chart(learning_curve_chart(curves[curves.experiment == fold]))
        traces = store.combined(folder, "replay")
        if not traces.empty:
            st.plotly_chart(action_distribution_chart(traces[traces.experiment == fold]))
        elif "increase_steps" in selected:
            st.bar_chart(
                selected.groupby("controller")[
                    ["decrease_steps", "maintain_steps", "increase_steps"]
                ].sum()
            )
        for key in ["episodes", "exposure", "timings", "summary_seed", "scenario_results"]:
            with st.expander(key.replace("_", " ").title()):
                st.dataframe(store.combined(folder, key))
    elif view == "Diagnostics":
        tables = sorted(
            p.stem
            for p in folder.glob("*.csv")
            if p.stem.split("__")[0]
            in {
                "errors",
                "sensitivity",
                "surface",
                "importance",
                "predictions",
                "by_scenario",
                "historical_rollout",
                "pulses",
                "historical",
                "supply_lags",
            }
        )
        if tables:
            key = st.selectbox("Diagnostic table", tables)
            frame = store.table(folder, key)
            if key.startswith("surface"):
                configuration = st.selectbox(
                    "Surface configuration", sorted(frame.configuration.unique())
                )
                outlet = st.slider("Surface outlet temperature (°C)", 15.0, 35.0, 25.0, 0.5)
                subset = frame[
                    (frame.configuration == configuration) & (frame["Outlet Avg Temp"] == outlet)
                ]
                grid = subset.pivot_table(
                    index="Cooling Supply Average", columns="load_fraction", values="PUE"
                )
                fig = go.Figure(go.Surface(x=100 * grid.columns, y=grid.index, z=grid.to_numpy()))
                fig.update_layout(
                    scene={
                        "xaxis_title": "Load (%)",
                        "yaxis_title": "Supply (°C)",
                        "zaxis_title": "Predicted PUE",
                    }
                )
                st.plotly_chart(fig)
                st.caption(
                    "Simulator predictions over the training supply range. Individual loads can have narrower observed ranges."
                )
            elif {"target", "mae", "partition"} <= set(frame):
                st.plotly_chart(
                    px.bar(frame, x="target", y="mae", color="partition", barmode="group")
                )
            elif {"actual", "predicted", "target"} <= set(frame):
                target = st.selectbox("Prediction target", sorted(frame.target.unique()))
                st.plotly_chart(
                    px.scatter(frame[frame.target == target], x="actual", y="predicted")
                )
            elif {"scenario", "shift", "Outlet Avg Temp"} <= set(frame):
                st.plotly_chart(
                    px.bar(
                        frame,
                        x="scenario",
                        y="Outlet Avg Temp",
                        color=frame["shift"].astype(str),
                        barmode="group",
                    )
                )
            st.dataframe(frame)
        else:
            st.info("No model diagnostics were recorded with this experiment.")
    elif view == "3D replay":
        replay_view(
            folder,
            store.combined(folder, "episodes"),
            cfg.get("config", cfg).get("outlet_limit", 29),
        )
    else:
        raw = store.table(folder, "source")
        if raw.empty:
            st.info(
                "The original AAU observations were not bundled with this historical experiment."
            )
        else:
            scenario = st.selectbox("Source scenario", sorted(raw.scenario.unique()))
            st.dataframe(raw[raw.scenario == scenario])


def compare(items):
    labels = {m["id"]: m["name"] for m in items}
    ids = st.multiselect("Compare saved experiments", list(labels), format_func=labels.get)
    if len(ids) < 2:
        return
    st.caption(
        "Side-by-side results. Power savings within each run use that run’s rule-based baseline."
    )
    conditions = []
    for identifier in ids:
        folder = store.record(identifier)
        info = store.meta(folder)
        cfg = info["settings"]
        st.subheader(info["name"])
        st.dataframe(scores(folder))
        with st.expander(
            "Training, variability and prediction accuracy", key="details" + identifier
        ):
            st.json(cfg)
            for key in ["summary_seed", "summary_scenario", "timings"]:
                st.dataframe(store.combined(folder, key))
            for path in folder.glob("errors*.csv"):
                st.dataframe(store.table(folder, path.stem))
        conditions.append(
            [
                cfg.get("dataset_fingerprint"),
                cfg.get("variant"),
                cfg.get("folds"),
                cfg.get("config", cfg).get("horizon"),
                cfg.get("config", cfg).get("outlet_limit"),
                cfg.get("data_and_code")
                or (None if info["git"].get("dirty") else info["git"].get("commit")),
                cfg.get("config", cfg).get("trees"),
                cfg.get("config", cfg).get("model_seed", next(iter(cfg.get("seeds", [])), None)),
                cfg.get("legacy_termination", False),
                cfg.get("safe_starts", True),
            ]
        )
    if any(x != conditions[0] for x in conditions) or any(v is None for v in conditions[0]):
        st.warning(
            "Evaluation settings differ or their provenance is incomplete. Direct pairing is unavailable."
        )
    else:
        st.caption("Recorded dataset, simulator version, split, horizon and safety limit agree.")
        keys = [
            "experiment",
            "scenario",
            "seed",
            "episode",
            "start_row",
            "horizon",
            "steps",
            "controller",
        ]
        reference = store.combined(store.record(ids[0]), "episodes")
        for identifier in ids[1:]:
            candidate = store.combined(store.record(identifier), "episodes")
            if not all(set(keys) <= set(frame) for frame in [candidate, reference]):
                continue
            paired = reference.query("steps == horizon").merge(
                candidate.query("steps == horizon"),
                on=keys,
                suffixes=("_reference", "_candidate"),
                validate="one_to_one",
            )
            if paired.empty:
                st.caption("No matched full-horizon episodes for the same controller.")
            else:
                paired["power_difference_kw"] = (
                    paired.mean_p_dc_candidate - paired.mean_p_dc_reference
                )
                st.caption(
                    f"{labels[identifier]} minus {labels[ids[0]]} on matched full-horizon episodes."
                )
                st.dataframe(
                    paired.groupby("controller").power_difference_kw.agg(["count", "mean", "std"])
                )


def browse(items, presentation):
    st.header("Saved Experiments")
    query = st.text_input("Search by name or identifier").casefold()
    filtered = [m for m in items if query in (m["name"] + " " + m["id"]).casefold()]
    with st.expander("Filters and sorting"):
        for label, key in [
            ("Transition model", "variant"),
            ("Controller", "controllers"),
            ("Split", "folds"),
            ("Status", "status"),
        ]:

            def values(m, key=key):
                val = m.get(key, m["settings"].get(key, []))
                return val if isinstance(val, list) else [val]

            options = sorted({v for m in items for v in values(m)})
            selected = st.multiselect(label, options)
            if selected:
                filtered = [m for m in filtered if set(selected).intersection(values(m))]
        since = st.date_input("Created on or after", value=None)
        if since:
            filtered = [m for m in filtered if date.fromisoformat(m["created"][:10]) >= since]
        if st.checkbox("Favourites only"):
            filtered = [m for m in filtered if m["favourite"]]
        sort = st.selectbox("Sort", ["Newest", "Oldest", "Name"])
    filtered.sort(
        key=lambda m: m["name"].casefold() if sort == "Name" else m["created"],
        reverse=sort == "Newest",
    )
    if filtered:
        names = {m["id"]: m["name"] for m in filtered}
        identifier = st.selectbox(
            "Experiment", list(names), format_func=lambda i: f"{names[i]} · {i[:8]}"
        )
        folder = store.record(identifier)
        info = store.meta(folder)
        size = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
        st.caption(
            f"{info['name']} · {info['status'].title()} · {size / 1048576:.2f} MiB · {info['settings'].get('variant', '')} · {info['created'][:10]}"
        )
        st.dataframe(scores(folder), hide_index=True)
        if st.button("Load Experiment", type="primary"):
            st.session_state.saved_id = identifier
            st.session_state.saved_view = True
            st.rerun()
        with st.expander("Experiment metadata"):
            st.json(info)
        package = st.radio("Package", ["Presentation", "Full research"], horizontal=True)
        st.download_button(
            "Export experiment",
            store.archive(folder, package == "Full research"),
            identifier + ".zip",
        )
        if not presentation:
            with st.expander("Manage experiment"):
                name = st.text_input("Experiment name", info["name"], key="name" + identifier)
                notes = st.text_area("Notes", info["notes"], key="notes" + identifier)
                fav = st.checkbox("Favourite", info["favourite"], key="fav" + identifier)
                if st.button("Save changes") and name.strip():
                    store.update(folder, name=name.strip(), notes=notes, favourite=fav)
                    st.rerun()
                confirmed = st.checkbox(
                    "Confirm permanent deletion of this experiment", key="del" + identifier
                )
                if st.button("Delete experiment", disabled=not confirmed):
                    shutil.rmtree(folder)
                    st.rerun()
    else:
        st.info("No saved experiments match.")
    compare(items)
    if not presentation:
        upload = st.file_uploader("Import experiment package", type="zip")
        if upload and st.button("Import package"):
            store.restore_package(upload.getvalue())
            st.rerun()


def library_navigation():
    prefs = store.library() / "presentation.json"
    try:
        config = json.loads(prefs.read_bytes()) if prefs.exists() else {}
    except (ValueError, OSError):
        config = {}
        st.warning("Presentation preferences could not be read.")
    mode = st.sidebar.toggle(
        "Presentation Mode", value=config.get("enabled", False), key="presentation_enabled"
    )
    if mode != config.get("enabled", False):
        config["enabled"] = mode
        store.write_json(prefs, config)
        st.session_state.saved_view = mode
    page = st.sidebar.radio(
        "Workspace",
        ["Saved Experiments"] if mode else ["Research", "Saved Experiments"],
        key="library_workspace",
    )
    if page == "Research" and not mode:
        return
    items = entries()
    if mode and items:
        names = {m["id"]: m["name"] for m in items}
        default = config.get("default")
        if default and default not in names:
            st.warning("The default experiment is missing. Select another saved experiment.")
        selected = st.sidebar.selectbox(
            "Default presentation experiment",
            [None, *names],
            index=list(names).index(default) + 1 if default in names else 0,
            format_func=lambda i: names.get(i, "Choose an experiment"),
        )
        if selected != default and selected is not None:
            config["default"] = selected
            store.write_json(prefs, config)
            st.session_state.update(saved_id=selected, saved_view=True)
        if selected:
            st.session_state.setdefault("saved_id", selected)
            st.session_state.setdefault("saved_view", True)
    if st.session_state.get("saved_view") and st.session_state.get("saved_id"):
        if st.sidebar.button("Browse Saved Experiments"):
            st.session_state.saved_view = False
            st.rerun()
        try:
            show_experiment(store.record(st.session_state.saved_id))
        except (KeyError, ValueError, OSError, IndexError, TypeError) as error:
            st.error(
                f"Cannot display this experiment: {error}. Browse Saved Experiments to choose another."
            )
    else:
        try:
            browse(items, mode)
        except (KeyError, ValueError, OSError, zipfile.BadZipFile, TypeError) as error:
            st.error(f"Cannot read experiment: {error}")
    st.stop()
