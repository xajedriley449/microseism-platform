"""Diagnostics and a training-only regional share reference for the 6306 replay."""
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay_regions import Regions, ZONES, MINING, WORKSPACE, replay
from score_regions import block_resamples, bootstrap_interval, poisson_nll

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
COHORT = WORKSPACE / "chazhi_st_event_process/results/v3_marked_process/6306/cohort.csv"


def training_shares():
    cohort = pd.read_csv(COHORT)
    strict = cohort.loc[cohort.split.eq("train") & cohort.eligible.eq(1)]
    if len(strict) != 433 or strict.n_cd.sum() != 415:
        raise ValueError("Unexpected strict training set")
    usable = strict.loc[strict.d2_face_observed.eq(1)].set_index("date")
    if len(usable) != 421:
        raise ValueError("Unexpected training days with reference geometry")
    site = replay.frozen_replay.load_site("6306")
    site_day = np.array([d.isoformat() for d in site.dates])
    event_dates = site_day[site.times.astype(int)]
    selected = np.isin(event_dates, usable.index) & (site.energy_j >= 1e4)
    events = pd.DataFrame(site.voxels[selected], columns=["ix", "iy", "iz"])
    events["date"] = event_dates[selected]
    np.testing.assert_array_equal(events.groupby("date").size().reindex(usable.index, fill_value=0), usable.n_cd)

    positions = pd.read_csv(MINING).set_index("source_day")
    regions = Regions(*site.edges[:2])
    counts = np.zeros(len(ZONES), dtype=int)
    for day, group in events.groupby("date"):
        lag = (date.fromisoformat(day) - timedelta(days=2)).isoformat()
        if positions.loc[lag, "chainage_status"] != "reported_valid":
            raise ValueError(f"Missing original training D-2 front on {day}")
        labels = regions.labels(float(positions.loc[lag, "face_u_m"]))
        ix, iy = group[["ix", "iy"]].to_numpy(dtype=int).T
        counts += np.bincount(labels[ix, iy], minlength=len(ZONES))
    return counts, (counts + 1) / (counts.sum() + len(ZONES)), len(usable)


def score():
    hist_count, share, training_days = training_shares()
    data = pd.read_csv(RESULTS / "daily_regions.csv")
    def wide(col):
        return data.pivot(index="date", columns="zone", values=col).loc[:, ZONES]
    obs = wide("observed")
    count = wide("mu_common").iloc[:, 0].to_numpy()
    ref = wide("expected_reference").to_numpy()
    new = wide("expected_corrected").to_numpy()
    y = obs.to_numpy()
    static = count[:, None] * share
    dates = [date.fromisoformat(d) for d in obs.index]
    groups = {
        "14d": [(d - dates[0]).days // 14 for d in dates],
        "month": [(d.year, d.month) for d in dates],
    }
    rng = np.random.default_rng(6320)
    blocks = {key: block_resamples(labels, 20000, rng) for key, labels in groups.items()}

    def delta_row(ref_scores, new_scores):
        delta = new_scores - ref_scores
        return {"reference": float(ref_scores.mean()), "corrected": float(new_scores.mean()),
                "delta": float(delta.mean()),
                "intervals": {k: bootstrap_interval(delta, v) for k, v in blocks.items()}}

    static_counts = []
    for model, ex in (("training_share", static), ("reference", ref), ("corrected", new)):
        absolute = np.abs(y - ex)
        nll = poisson_nll(y, ex)
        for i, zone in enumerate(ZONES):
            static_counts.append({"model": model, "zone": zone, "observed": int(y[:, i].sum()),
                                  "expected": float(ex[:, i].sum()), "mae": float(absolute[:, i].mean()),
                                  "poisson_nll": float(nll[:, i].mean())})
        static_counts.append({"model": model, "zone": "sum_of_regional_errors", "observed": int(y.sum()),
                              "expected": float(ex.sum()), "mae": float(absolute.sum(axis=1).mean()),
                              "poisson_nll": float(nll.sum(axis=1).mean())})
    pd.DataFrame(static_counts).to_csv(RESULTS / "training_share_comparison.csv", index=False)

    ae_ref, ae_new = np.abs(ref - y), np.abs(new - y)
    zone_conditions = {}
    for i in range(2):
        zone = ZONES[i]
        zone_conditions[zone] = {}
        for label, mask in (("positive", y[:, i] > 0), ("zero", y[:, i] == 0)):
            subgroup_rng = np.random.default_rng(820 + i)
            subset_groups = {key: block_resamples([group[j] for j in np.flatnonzero(mask)], 20000, subgroup_rng)
                             for key, group in groups.items()}
            delta = ae_new[mask, i] - ae_ref[mask, i]
            zone_conditions[zone][label] = {
                "days": int(mask.sum()), "mae_reference": float(ae_ref[mask, i].mean()),
                "mae_corrected": float(ae_new[mask, i].mean()),
                "delta": float(delta.mean()),
                "intervals": {k: bootstrap_interval(delta, v) for k, v in subset_groups.items()},
                "contribution_to_mean_delta_over_all_days": float(delta.sum() / len(dates)),
            }

    joint_ref = poisson_nll(y, ref).sum(axis=1)
    joint_new = poisson_nll(y, new).sum(axis=1)
    joint_static = poisson_nll(y, static).sum(axis=1)
    output = {
        "training_share_benchmark": {"days": training_days,
            "observed_counts": dict(zip(ZONES, hist_count.tolist(), strict=True)),
            "fixed_shares": dict(zip(ZONES, share.tolist(), strict=True)),
            "estimator": "Laplace-smoothed strict training-event proportions; same evaluation-day total"},
        "sum_of_four_daily_absolute_errors": delta_row(ae_ref.sum(axis=1), ae_new.sum(axis=1)),
        "four_region_poisson_loss": delta_row(joint_ref, joint_new),
        "four_region_poisson_loss_static_vs_corrected": delta_row(joint_static, joint_new),
        "by_record_status": zone_conditions,
    }
    (RESULTS / "diagnostics.json").write_text(json.dumps(output, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    score()


