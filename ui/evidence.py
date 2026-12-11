"""Read-only evidence pages. No model objects or training entry points are loaded."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import plotly.express as px
import streamlit as st

from data_centre_rl.data import attach_metadata
from data_centre_rl.experiments import CONTROLLERS
from ui.charts import dark_layout, replay_chart
from ui.room3d import matched_peer, render_room
from ui.theme import CONTROLLER_COLOURS

ROOT = Path(__file__).resolve().parents[1]
DEAD = ROOT / "artifacts/deadline"
DIAG = ROOT / "artifacts/phase_6b_2r/1796625774961"
PAGES = [
    "Home",
    "Dataset & Surrogate",
    "Controllers",
    "Training",
    "Compare",
    "Diagnostics",
    "About",
]


@st.cache_data(show_spinner=False)
def csv_cached(path, mtime, size):
    return pd.read_csv(path)


def table(path):
    stat = path.stat()
    return csv_cached(path, stat.st_mtime_ns, stat.st_size)


@st.cache_data(show_spinner=False)
def verified_csv(path, expected, mtime, size):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return pd.read_csv(path)


def checked(path, expected):
    stat = path.stat()
    return verified_csv(path, expected, stat.st_mtime_ns, stat.st_size)


def choose(label, options, key, default=None):
    """Store durable values independently of Streamlit's transient widget keys."""
    memory = st.session_state.setdefault("view_selections", {})
    value = memory.get(key, default)
    options = list(options)
    current = value if value in options else options[0]
    chosen = st.selectbox(label, options, index=options.index(current), key="widget_" + key)
    memory[key] = chosen
    return chosen


def kpis(items):
    for col, (label, value) in zip(st.columns(len(items)), items, strict=True):
        col.metric(label, value)


def partition(key):
    return choose(
        "Evaluation partition", ["Development · four V2 folds", "Final · 100% IT load"], key
    )


def verified_home(events=False):
    provenance = st.expander("Replay partition and split")
    with provenance:
        label = choose(
            "Replay partition",
            ["Final · 100% IT load", "Development · four V2 folds"],
            "home_partition",
        )
    stage = "final" if label.startswith("Final") else "development"
    if not (DEAD / stage).is_dir():
        st.info("No deadline replay available. Open Saved Experiments to load a recorded episode.")
        return
    try:
        with provenance:
            fold = choose(
                "Replay split",
                sorted(p.name for p in (DEAD / stage).iterdir() if p.is_dir()),
                "home_fold",
            )
        split = DEAD / stage / fold
        cols = st.columns([1, 1.8, 1.8, 2.5, 1])
        with cols[0]:
            seed = choose(
                "Replay seed",
                sorted(int(p.name) for p in split.iterdir() if p.name.isdigit()),
                "home_seed",
            )
        base = split / str(seed)
        names = [n for n in CONTROLLERS if (base / n / "complete.json").exists()]
        with cols[1]:
            name = choose("Viewer controller", names, "home_controller", "Rule-based")
        with cols[2]:
            other = choose("Compare with", ["None", *[n for n in names if n != name]], "home_peer")

        def load(controller):
            folder = base / controller
            meta = json.loads((folder / "complete.json").read_bytes())
            if (meta["controller"], meta["fold"], meta["seed"]) != (controller, fold, seed):
                raise ValueError("Incompatible run identity")
            eps, steps = [
                checked(folder / f, meta["hashes"][f]).assign(controller=controller, seed=seed)
                for f in ("episodes.csv", "steps.csv.gz")
            ]
            return eps, steps, meta

        eps, traces, meta = load(name)
        left, right = cols[3:5]
        with left:
            scenario = choose("Replay scenario", sorted(eps.scenario.unique()), "home_scenario")
        with right:
            episode = choose(
                "Replay episode",
                sorted(eps.loc[eps.scenario == scenario, "episode"].unique()),
                "home_episode",
            )
        selected = eps[(eps.scenario == scenario) & (eps.episode == episode)]
        if len(selected) != 1:
            raise ValueError("Ambiguous episode identity")
        outcome = selected.iloc[0]
        trace = traces[(traces.scenario == scenario) & (traces.episode == episode)].sort_values(
            "step"
        )
        gate = json.loads((DEAD / "final_integrity.json").read_bytes())
        freeze_path = DEAD / "final_freeze.json"
        if hashlib.sha256(freeze_path.read_bytes()).hexdigest() != gate["freeze_sha256"]:
            raise ValueError("Frozen protocol identity mismatch")
        cfg = json.loads(freeze_path.read_bytes())
        limit = cfg["outlet_limit_c"]
        fingerprints = (
            gate["input_sha256"]
            if stage == "final"
            else json.loads((DIAG / "manifest.json").read_bytes())["inputs_sha256"]
        )
        raw = attach_metadata(
            checked(ROOT / "data/raw/AAU" / (scenario + ".csv"), fingerprints[scenario]),
            scenario + ".csv",
        )
        if (
            not trace.horizon.eq(cfg["horizon"]).all()
            or not trace.start_row.eq(outcome.start_row).all()
        ):
            raise ValueError("Replay start or horizon differs from episode record")
        peer = None
        if other != "None":
            _, other_rows, peer_meta = load(other)
            if all(meta[k] == peer_meta[k] for k in ("bounds", "terminal_coefficient")):
                peer = matched_peer(trace, other_rows)
            if peer is None:
                st.warning(
                    "Comparison unavailable. The saved episode identity or exogenous readings differ."
                )
        st.caption(
            f"{fold} · seed {seed} · start row {outcome.start_row} · {outcome.steps}/{outcome.horizon} steps · {limit:g} °C limit · {outcome.end_reason}"
        )
        kpis(
            [
                ("Episode power", f"{outcome.mean_p_dc:.3f} kW"),
                ("Mean PUE", f"{outcome.mean_pue:.2f}"),
                ("Mean outlet", f"{outcome.mean_outlet_temperature:.2f} °C"),
                ("Mean supply", f"{trace.proposed_supply.mean():.2f} °C"),
                ("Minimum margin", f"{limit - outcome.max_outlet_temperature:+.2f} °C"),
            ]
        )
        summary = eps.merge(traces[["scenario", "configuration"]].drop_duplicates(), on="scenario")
        agents = {name: SimpleNamespace(trajectories=traces)}
        if peer is not None:
            agents[other] = SimpleNamespace(trajectories=peer)
            st.caption(
                f"Matched {name} − {other} · common-step mean power difference {trace.set_index('step').P_DC.sub(peer.set_index('step').P_DC).dropna().mean():+.3f} kW"
            )
        if events:
            trace = trace.assign(
                margin_c=limit - trace.outlet_temperature,
                switched=trace.action.diff().fillna(0).ne(0),
            )
            st.plotly_chart(
                dark_layout(
                    px.line(
                        trace, x="step", y="margin_c", labels={"margin_c": "Safety margin (°C)"}
                    ).add_hline(y=0, line_dash="dash")
                ),
                width="stretch",
            )
            cols = [
                "step",
                "action",
                "switched",
                "outlet_temperature",
                "margin_c",
                "violation",
                "supply_clipped",
                "fallback",
            ]
            st.dataframe(trace[[c for c in cols if c in trace]], hide_index=True)
            return
        render_room(trace, peer, agents, summary, raw, outcome, limit)
        st.plotly_chart(replay_chart(trace, limit, peer), width="stretch")
    except (OSError, ValueError, KeyError, IndexError) as exc:
        st.warning(f"Replay unavailable: {exc}. Open Saved Experiments to browse other recordings.")


METRICS = {
    "Power savings (%)": "power_saving_pct",
    "Facility power (kW)": "mean_power_kw",
    "PUE": "mean_pue",
    "Episodes with violations (%)": "episode_violation_pct",
    "Violating steps (%)": "pooled_violating_step_pct",
    "Completion (%)": "completion_pct",
    "Peak outlet (°C)": "max_outlet_c",
    "Switching fraction": "switching_rate",
    "Reward per step": "reward_per_step",
    "Training time (s)": "training_seconds",
    "Evaluation time (s)": "evaluation_seconds",
}


def compare():
    label = partition("compare_partition")
    stage = "development" if label.startswith("Development") else "final"
    folder = DEAD / "results" / stage
    if not all(
        (folder / name).is_file()
        for name in ["runs.csv", "episodes.csv", "summary.csv", "fold.csv", "seed.csv"]
    ):
        st.info("Verified run records unavailable.")
        return
    runs = table(folder / "runs.csv")
    names = list(dict.fromkeys(runs.controller))
    memory = st.session_state.setdefault("view_selections", {})
    if "compare_names" not in st.session_state:
        st.session_state.compare_names = [
            n for n in memory.get("compare_controllers", names) if n in names
        ]

    def set_names(values):
        st.session_state.compare_names = values

    with st.expander("Controller and run filters"):
        a, b = st.columns(2)
        a.button("Select all controllers", on_click=set_names, args=(names,))
        b.button("Clear controllers", on_click=set_names, args=([],))
        selected = st.multiselect("Controllers to compare", names, key="compare_names")
        folds = st.multiselect(
            "Evaluation folds",
            sorted(runs.fold.unique()),
            default=sorted(runs.fold.unique()),
            key=stage + "_folds",
        )
        seeds = st.multiselect(
            "Evaluation seeds",
            sorted(runs.seed.unique()),
            default=sorted(runs.seed.unique()),
            key=stage + "_seeds",
        )
    memory["compare_controllers"] = selected
    sub = runs[runs.controller.isin(selected) & runs.fold.isin(folds) & runs.seed.isin(seeds)]
    kpis(
        [
            ("Matched runs", f"{len(sub)} / {len(runs)}"),
            ("Episodes", f"{sub.evaluated_episodes.sum():,}"),
            ("Benchmark passes", f"{sub.benchmark_met.sum()} / {len(sub)}"),
            ("Controllers", str(sub.controller.nunique())),
        ]
    )
    st.caption(
        "Pass requires ≥1% savings versus matched hysteresis with no worse episode or step violations, serious termination or completion. Hysteresis supplies the reference. Starts repeat across seeds."
    )
    if not sub.empty:
        metric = METRICS[st.selectbox("Comparison metric", list(METRICS))]
        means = (
            sub.groupby("controller")[metric]
            .agg("max" if metric == "max_outlet_c" else "mean")
            .reset_index()
        )
        fig = px.bar(
            means,
            x="controller",
            y=metric,
            color="controller",
            color_discrete_map=CONTROLLER_COLOURS,
            text_auto=".3f",
        )
        if metric == "power_saving_pct":
            fig.add_hline(y=1, line_dash="dash", annotation_text="1% target")
        st.plotly_chart(dark_layout(fig), width="stretch")
        by = sub.groupby("controller")
        summary = by[
            [
                "power_saving_pct",
                "mean_power_kw",
                "mean_pue",
                "pooled_violating_step_pct",
                "completion_pct",
            ]
        ].mean()
        summary["passing_runs"] = by.benchmark_met.sum()
        summary["runs"] = by.size()
        st.dataframe(summary, width="stretch")
        with st.expander("Individual matched runs"):
            st.dataframe(sub, hide_index=True)
    else:
        st.info("Select a controller, fold and seed to display results.")
    st.download_button("Export filtered runs", sub.to_csv(index=False), f"{stage}_filtered.csv")
    st.download_button(
        "Download verified results", (folder / "runs.csv").read_bytes(), f"{stage}_runs.csv"
    )
    with st.expander("Full-partition fold and seed tables"):
        for key in ["fold", "seed"]:
            st.caption(f"Unfiltered {stage} means by {key}")
            st.dataframe(table(folder / (key + ".csv")), hide_index=True)
    with st.expander("Episode outcomes and policy inference"):
        eps = table(folder / "episodes.csv")
        st.dataframe(
            eps.merge(sub[["controller", "fold", "seed"]], on=["controller", "fold", "seed"]),
            hide_index=True,
        )
        if (DEAD / "inference.csv").exists():
            st.caption(
                "Policy-only CPU latency · final policies on common development observations"
            )
            st.dataframe(
                table(DEAD / "inference.csv").query("controller in @selected and seed in @seeds"),
                hide_index=True,
            )


def controllers(available):
    descriptions = [
        "Global 20 °C target · moves by half a degree; legacy recordings held the initial supply.",
        "Temperature thresholds with release band and minimum dwell.",
        "Off-policy tabular control · greedy evaluation with visit safeguards.",
        "On-policy tabular control · sampled next action during training.",
        "Neural action values · replay buffer, target network, learning rate 0.001.",
        "Clipped policy gradient · 256-step rollouts, learning rate 0.0003.",
        "Stateless upper and lower outlet thresholds.",
    ]
    rows = []
    for name, detail in zip(CONTROLLERS, descriptions, strict=True):
        checkpoints = list((DEAD / "final").glob("100pct/*/" + name + "/agent.*"))
        rows.append(
            {
                "Controller": name,
                "Policy": detail,
                "Research availability": "Ready" if name in available else "Dependency missing",
                "Final checkpoints": len(checkpoints)
                if name in ["SARSA", "Q-Learning", "DQN", "PPO"]
                else "Rule",
            }
        )
    kpis(
        [
            ("Controllers", str(len(rows))),
            ("Ready for research", str(len(available))),
            ("Learned policies", "4"),
            ("Control interval", "0.5 °C step"),
        ]
    )
    st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, width="stretch")
    st.markdown(
        "**Control actions** · 0 raises supply by 0.5 °C, 1 holds, and 2 lowers it by 0.5 °C. The simulator clips each command to training-derived bounds."
    )
    st.write(
        "Observations include inlet, outlet, supply, return and IT power. The safety encoder has 162 states and 486 state-action pairs. Reward penalises facility power, PUE, squared temperature excess and switching. A serious excess ends the episode with a remaining-horizon penalty."
    )
    st.button("Open Training", on_click=lambda: st.session_state.update(active_page="Training"))
    if len(available) < 7:
        st.code('python -m pip install -e ".[deep-rl]"')


def evidence_picker(label, options):
    key = st.selectbox(label, list(options))
    path = options[key]
    if path.is_file():
        df = table(path)
        st.caption(f"{path.relative_to(ROOT)} · {len(df):,} records")
        with st.expander("Recorded values", expanded=label != "Training evidence"):
            st.dataframe(df, hide_index=True, width="stretch")
        return df
    st.info("No saved evidence available for this selection.")
    return None


def diagnostics():
    if (
        st.radio(
            "Diagnostics view", ["Surrogate response", "Recorded safety timeline"], horizontal=True
        )
        == "Recorded safety timeline"
    ):
        verified_home(events=True)
        return
    choices = {
        "Command support and clipping": "command_summary",
        "Recursive error": "recursive_errors",
        "One-step MAE": "one_step",
        "Pulse response": "pulse_summary",
        "PUE consistency": "pue_consistency",
        "State aggregation": "state_aliasing",
        "Measured associations": "observed_associations",
    }
    if (DIAG / "fold_errors.csv").exists():
        scores = table(DIAG / "fold_errors.csv")
        target = st.selectbox("Held-out target", scores.target.unique())
        st.plotly_chart(
            dark_layout(
                px.bar(
                    scores[scores.target == target],
                    x="fold",
                    y="equal_scenario_mae",
                    color="variant",
                    barmode="group",
                    labels={
                        "equal_scenario_mae": "Mean absolute error",
                        "fold": "Development fold",
                    },
                )
            ),
            width="stretch",
        )
    evidence_picker("Diagnostic evidence", {k: DIAG / (v + ".csv") for k, v in choices.items()})
    st.caption(
        "Paired responses are simulator predictions. Support uses training observations. Exact trace checks cannot exclude every form of leakage."
    )


def training():
    choices = {
        "Development training runs": DEAD / "results/development/runs.csv",
        "Final training runs": DEAD / "results/final/runs.csv",
        "Learning rate, coverage and fallback": ROOT
        / "artifacts/phase_6b_2/1796625273461/agent_runs.csv",
    }
    for p in sorted((ROOT / "artifacts/duration_studies").glob("*/run_summary.csv")):
        choices["Training duration · " + p.parent.name] = p
    df = evidence_picker("Training evidence", choices)
    if df is not None and "optimizer_updates" in df:
        deep = df[df.optimizer_updates.gt(0)]
        kpis(
            [
                ("Deep fits", str(len(deep))),
                ("Transitions", f"{deep.transitions.sum():,.0f}"),
                ("Optimizer updates", f"{deep.optimizer_updates.sum():,.0f}"),
            ]
        )
        if not deep.empty:
            st.plotly_chart(
                dark_layout(
                    px.bar(
                        deep.groupby(
                            ["controller", "seed"], as_index=False
                        ).training_seconds.mean(),
                        x="seed",
                        y="training_seconds",
                        color="controller",
                        color_discrete_map=CONTROLLER_COLOURS,
                        barmode="group",
                        labels={"training_seconds": "Mean training time (s)"},
                    )
                ),
                width="stretch",
            )
        st.caption(
            "Deadline records contain counters and timings. A per-transition deep learning curve was not exported."
        )
    with st.expander("Recorded settings and checkpoints"):
        freeze = DEAD / "final_freeze.json"
        if freeze.exists():
            st.json(json.loads(freeze.read_bytes()), expanded=False)
        checkpoints = [
            {"Checkpoint": str(p.relative_to(ROOT)), "MiB": round(p.stat().st_size / 1048576, 2)}
            for p in (DEAD / "final").glob("*/*/*/agent.*")
        ]
        if checkpoints:
            st.dataframe(checkpoints, hide_index=True)
    hist = DEAD / "verified_history.csv"
    if hist.is_file():
        with st.expander("Recorded tabular learning history"):
            index = table(hist)
            opts = index[index.controller.isin(["Q-Learning", "SARSA"])]
            label = st.selectbox(
                "Learning record",
                opts.index,
                format_func=lambda i: " · ".join(
                    map(str, opts.loc[i, ["controller", "fold", "seed"]])
                ),
            )
            record = ROOT / "artifacts/saved_experiments" / opts.loc[label, "artifact"]
            path = next(record.glob("learning__*.csv"), None)
            if path:
                history = table(path)
                st.dataframe(history, hide_index=True)
                if "episode" in history and "average_reward_per_step" in history:
                    curve = history.set_index("episode").average_reward_per_step
                    group = opts[
                        (opts.controller == opts.loc[label, "controller"])
                        & (opts.fold == opts.loc[label, "fold"])
                    ]
                    curves = []
                    for run in group.itertuples():
                        stored = next(
                            (ROOT / "artifacts/saved_experiments" / run.artifact).glob(
                                "learning__*.csv"
                            ),
                            None,
                        )
                        if stored:
                            recorded = table(stored).set_index("episode")
                            curves.append(
                                recorded.average_reward_per_step.rolling(50, min_periods=1)
                                .mean()
                                .rename(run.seed)
                            )
                    aligned = pd.concat(curves, axis=1)
                    st.line_chart(
                        pd.DataFrame(
                            {
                                "Selected seed": curve,
                                "50-episode mean": aligned.mean(axis=1),
                                "Minimum seed mean": aligned.min(axis=1),
                                "Maximum seed mean": aligned.max(axis=1),
                            }
                        )
                    )
                    st.caption("Envelope spans available seeds within this fold and controller.")


def about():
    st.markdown("### Energy-efficient cooling under a thermal limit")
    for col, (heading, body) in zip(
        st.columns(3),
        [
            (
                "Measurements",
                "AAU inlet, outlet, supply, return and IT load form the observed state.",
            ),
            (
                "Simulation",
                "A train-only transition model drives the Gymnasium environment. Each controller selects a bounded cooling action.",
            ),
            (
                "Evaluation",
                "Matched episode starts expose power, reward, thermal violations and completion in the saved results.",
            ),
        ],
        strict=True,
    ):
        with col.container(border=True):
            st.subheader(heading)
            st.write(body)
    st.markdown("**Research limits**")
    st.write(
        "Supply temperature is an observational proxy for control. The dataset contains averaged temperatures and no logged actuator commands. Power and PUE are predicted separately and can disagree with their measured ratio."
    )
    st.write(
        "Grouped V2 folds keep related development traces together. Final evaluation used all four 100% load scenarios after the configurations were frozen. Full load lies beyond the development load range and earlier project work inspected the holdout."
    )
    st.code("python -m streamlit run app.py", language="powershell")
    for file in [
        "PROJECT_GUIDANCE.md",
        "DEADLINE_COMPLETION_RESULTS.md",
        "docs/validation/TRAINING_DURATION_PHASE_6B_2R.md",
    ]:
        path = ROOT / file
        if path.is_file():
            st.download_button(path.stem.replace("_", " ").title(), path.read_bytes(), path.name)
