"""Episode-weighted validation metrics, matched starts and scenario-level reporting."""

import numpy as np
import pandas as pd

from . import experiment_store as store

MATCH = ["scenario", "episode", "seed", "start_row", "horizon"]


def metrics(rows, reference, minutes, eligible):
    n = len(rows)
    stats = {
        "eligible_starts": eligible,
        "evaluated_episodes": n,
        "executed_steps": int(rows.steps.sum()) if n else 0,
    }
    if not n:
        return stats | {"matched_full_episodes": 0, "benchmark_met": None}
    steps = rows.steps
    full = steps.eq(rows.horizon)
    stats.update(
        mean_power_kw=rows.mean_p_dc.mean(),
        mean_pue=rows.mean_pue.mean(),
        episode_violation_pct=100 * rows.any_violation.mean(),
        pooled_violating_step_pct=100 * rows.violation_count.sum() / steps.sum(),
        mean_episode_violating_step_pct=100 * rows.violating_step_share.mean(),
        mean_outlet_c=rows.mean_outlet_temperature.mean(),
        max_outlet_c=rows.max_outlet_temperature.max(),
        switching_rate=rows.switching_rate.mean(),
        completion_pct=100 * full.mean(),
        early_thermal_episodes=int((~full & rows.end_reason.eq("violation")).sum()),
        data_end_episodes=int(rows.end_reason.eq("data_end").sum()),
        reward_per_step=rows.return_per_step.mean(),
        mean_episode_energy_kwh=(rows.mean_p_dc * steps * minutes / 60).mean()
        if minutes
        else np.nan,
    )
    stats.update(matched_full_episodes=0, benchmark_met=None)
    if reference is None or reference.empty:
        return stats
    pairs = rows.merge(
        reference,
        on=MATCH,
        how="outer",
        suffixes=("", "_base"),
        indicator=True,
        validate="one_to_one",
    )
    if not pairs["_merge"].eq("both").all():
        raise ValueError("Controller and hysteresis validation starts differ")
    saving = 100 * (1 - rows.mean_p_dc.mean() / reference.mean_p_dc.mean())
    matched = pairs[pairs.steps.eq(pairs.horizon) & pairs.steps_base.eq(pairs.horizon)]
    stats.update(
        power_saving_pct=saving,
        matched_full_episodes=len(matched),
        matched_full_saving_pct=100 * (1 - matched.mean_p_dc.mean() / matched.mean_p_dc_base.mean())
        if len(matched)
        else np.nan,
        benchmark_met=bool(
            saving >= 1
            and rows.any_violation.mean() <= reference.any_violation.mean()
            and rows.violation_count.sum() / steps.sum()
            <= reference.violation_count.sum() / reference.steps.sum()
        ),
    )
    return stats


def export_summaries(job, manifest, records):
    summaries, scenarios = [], []
    references = {}
    for spec in manifest:
        r = records[spec["id"]]
        if spec["algorithm"] == "Rule-based" and r["status"] == "completed":
            references[(spec["fold"], spec["variant"], spec["seed"])] = store.combined(
                store.record(r["artifact"]), "episodes"
            )
    for spec in manifest:
        r = records[spec["id"]]
        row = {
            key: spec[key]
            for key in ("id", "algorithm", "variant", "fold", "seed", "episodes", "schedule")
        }
        row.update(status=r["status"], error=r.get("error"), artifact=r.get("artifact"))
        if r["status"] == "completed":
            folder = store.record(r["artifact"])
            cfg = store.meta(folder)["settings"]
            eps = store.combined(folder, "episodes")
            ref = references.get((spec["fold"], spec["variant"], spec["seed"]))
            starts = cfg["eligible_validation_starts"]
            row.update(
                metrics(eps, ref, spec["step_minutes"], sum(starts.values())),
                excluded_scenarios=",".join(k for k, v in starts.items() if v == 0),
                training_seconds=cfg["training_seconds"],
                evaluation_seconds=cfg["evaluation_seconds"],
            )
            history = store.combined(folder, "learning")
            if "pair_coverage_pct" in history:
                row.update(
                    visited_pair_pct=history.pair_coverage_pct.iloc[-1],
                    trusted_pair_pct=history.trusted_pair_coverage_pct.iloc[-1],
                )
            probe = store.combined(folder, "probe")
            if len(probe):
                row.update(
                    probe_fallback_pct=probe.fallback_pct.iloc[-1],
                    probe_action_changed_pct=probe.action_changed_pct.iloc[-1],
                )
            for name, eligible in starts.items():
                local = eps[eps.scenario == name] if len(eps) else eps
                local_ref = ref[ref.scenario == name] if ref is not None and len(ref) else ref
                scenarios.append(
                    {
                        key: row[key]
                        for key in (
                            "id",
                            "algorithm",
                            "variant",
                            "fold",
                            "seed",
                            "episodes",
                            "schedule",
                            "status",
                        )
                    }
                    | {"scenario": name, "excluded": eligible == 0}
                    | metrics(local, local_ref, spec["step_minutes"], eligible)
                )
        summaries.append(row)
    store.table(job, "run_summary", pd.DataFrame(summaries))
    store.table(job, "scenario_summary", pd.DataFrame(scenarios))
