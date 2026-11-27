"""Historical forecasts and matched single-adjustment rollouts on balanced folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from data_centre_rl.data import load_csv_directory
from data_centre_rl.experiment_store import fingerprint, import_validation
from data_centre_rl.experiments import prepare_experiment
from data_centre_rl.scenario_splits import FOUR_FOLDS, allocation
from data_centre_rl.transition_model import VARIANTS

OUTLET = "Outlet Avg Temp"
SUPPLY = "Cooling Supply Average"
RETURN = "Cooling Return Average"


def markdown(frame):
    rows = [
        frame.columns,
        ["---"] * len(frame.columns),
        *frame.round(4).itertuples(index=False, name=None),
    ]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def rollouts(context):
    records = []
    for scenario, group in context.evaluation_data.groupby("scenario"):
        samples = group.sort_values("time").to_dict("records")
        for start in np.linspace(0, len(samples) - 21, 12, dtype=int):
            for shift in [-0.5, 0, 0.5, None]:
                state = samples[start].copy()
                desired = state[SUPPLY] + (shift or 0)
                bounded = float(np.clip(desired, *context.supply_bounds))
                for step in range(1, 21):
                    current = samples[start + step - 1]
                    state.update({k: current[k] for k in ["Inlet Temp Avg", "P_IT"]})
                    state[SUPPLY] = current[SUPPLY] if shift is None else bounded
                    prediction = context.model.predict_one(state)
                    state.update({k: prediction[k] for k in [OUTLET, RETURN]})
                    if step in (1, 5, 10, 20):
                        records.append(
                            {
                                "scenario": scenario,
                                "start": start,
                                "step": step,
                                "shift": shift,
                                "clipped": desired != bounded,
                                "outlet": prediction[OUTLET],
                                "power": prediction["P_DC"],
                                "actual_outlet": samples[start + step][OUTLET],
                                "actual_power": samples[start + step]["P_DC"],
                            }
                        )
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw/AAU")
    parser.add_argument("--trees", type=int, default=30)
    parser.add_argument("--experiment-name")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    data = load_csv_directory(args.data_dir)
    out = Path("artifacts/balanced_experiments/validation")
    out.mkdir(parents=True, exist_ok=True)
    allocation(data).to_csv(out / "allocation.csv", index=False)
    forecasts = []
    paths = []
    lag = []
    for name, group in data.groupby("scenario"):
        changes = group[SUPPLY].diff()
        for k in (1, 5, 10, 20):
            lag.append(
                {
                    "scenario": name,
                    "lag": k,
                    "supply_min": group[SUPPLY].min(),
                    "supply_max": group[SUPPLY].max(),
                    "supply_sd": group[SUPPLY].std(),
                    "lag_correlation": changes.corr(group[OUTLET].shift(-k) - group[OUTLET]),
                }
            )
    for fold in FOUR_FOLDS:
        for variant in VARIANTS:
            ctx = prepare_experiment(
                data, split_name=fold, variant=variant, trees=args.trees, seed=42
            )
            predictions = ctx.diagnostics.evaluation_predictions
            for (scenario, target), group in predictions.groupby(["scenario", "target"]):
                err = group.predicted - group.actual
                forecasts.append(
                    {
                        "fold": fold,
                        "variant": variant,
                        "scenario": scenario,
                        "target": target,
                        "trees": ctx.model.n_estimators,
                        "MAE": err.abs().mean(),
                        "RMSE": np.sqrt((err**2).mean()),
                        "R2": r2_score(group.actual, group.predicted)
                        if group.actual.nunique() > 1
                        else np.nan,
                    }
                )
            paths.append(rollouts(ctx).assign(fold=fold, variant=variant))
            print(fold, variant, flush=True)
    forecasts = pd.DataFrame(forecasts)
    paths = pd.concat(paths)
    keys = ["fold", "variant", "scenario", "start", "step"]
    pulse = paths[paths["shift"].abs() == 0.5].merge(
        paths[paths["shift"] == 0][keys + ["outlet", "power"]], on=keys, suffixes=("", "_hold")
    )
    pulse["delta_outlet"] = pulse.outlet - pulse.outlet_hold
    pulse["delta_power"] = pulse.power - pulse.power_hold
    pulse["abs_response"] = pulse.delta_outlet.abs()
    pulse["wrong_temp"] = (pulse.delta_outlet * pulse["shift"]) < -1e-8
    pulse["wrong_power"] = (pulse.delta_power * pulse["shift"]) > 1e-8
    hist = paths[paths["shift"].isna()].copy()
    hist["outlet_MAE"] = (hist.outlet - hist.actual_outlet).abs()
    hist["power_MAE"] = (hist.power - hist.actual_power).abs()
    lag = pd.DataFrame(lag)
    for name, frame in [
        ("historical", forecasts),
        ("pulses", pulse),
        ("historical_rollout", hist),
        ("supply_lags", lag),
    ]:
        frame.to_csv(out / (name + ".csv"), index=False)
    if not args.no_save:
        import_validation(
            out,
            {"dataset_fingerprint": fingerprint(data), "trees": args.trees},
            args.experiment_name,
        )
    report = [
        "# Cooling action validation",
        "Four disjoint balanced test folds. Tree count selected using outlet mean absolute error on the last fifth of each training scenario, then refitted on all training rows. No test outcomes enter selection.",
        "## Historical one-step forecasts",
        "Equal-scenario averages. MAE is mean absolute error, RMSE is root mean squared error and R² is the coefficient of determination. Power is kW and temperature is °C.",
        markdown(
            forecasts[forecasts.target.isin([OUTLET, "P_DC"])]
            .groupby(["fold", "variant", "target"])[["MAE", "RMSE", "R2"]]
            .mean()
            .reset_index()
        ),
        "## Single adjustments and delayed responses",
        "Twelve evenly spaced starts per held-out scenario. One ±0.5 °C supply adjustment followed by maintain, compared with maintain throughout, with identical recorded workload and inlet paths. Diagnostic rollouts continue for 20 steps even above the policy safety limit. Clipping is a fraction of attempted initial adjustments. Sign reversals count colder supply predicting higher outlet or lower facility power (power also includes IT).",
        markdown(
            pulse.groupby(["variant", "step"])[
                ["abs_response", "clipped", "wrong_temp", "wrong_power"]
            ]
            .mean()
            .reset_index()
        ),
        "## Recursive historical stability",
        "Using the recorded supply at each step, predictions feed back outlet and return. Error growth measures forecast drift.",
        markdown(
            hist.groupby(["variant", "step"])[["outlet_MAE", "power_MAE"]].mean().reset_index()
        ),
        "## Source variation and lags",
        "Within-scenario sample variability of supply and correlation of supply increments with future outlet change. Aggregated correlations are descriptive and confounded by demand and feedback.",
        markdown(
            lag.groupby("lag")[["supply_min", "supply_max", "supply_sd", "lag_correlation"]]
            .mean()
            .reset_index()
        ),
        "AAU logs no commanded cooling actions. Accurate historical forecasts cannot verify causal responses to hypothetical actions. Full per-start, fold and scenario records are written under artifacts/balanced_experiments/validation.",
    ]
    path = Path("docs/validation/COOLING_ACTION_REPORT.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
