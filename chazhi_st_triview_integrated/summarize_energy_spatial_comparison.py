"""Pair held-out energy allocation scores on the identical native-grid events."""

import json

import numpy as np
import pandas as pd

from train_energy_spatial_head import BUDGETS, OUTPUT


def paired_ci(daily, eligible_dates, outcome, denominator, block_days=14):
    sample = pd.DataFrame(index=pd.DatetimeIndex(pd.to_datetime(eligible_dates)))
    records = daily.copy()
    records.index = pd.to_datetime(records.index)
    sample = sample.join(records[[outcome, denominator]]).fillna(0)
    grouped = sample.groupby((sample.index - sample.index.min()).days // block_days).sum()
    if len(grouped) < 3:
        return np.nan, np.nan
    draws = np.random.default_rng(934).integers(0, len(grouped), size=(2400, len(grouped)))
    sums = grouped.to_numpy()[draws].sum(axis=1)
    valid = sums[:, 1] > 0
    return np.quantile(sums[valid, 0] / sums[valid, 1], [.025, .975])


def score_one(candidate, anchor, dates, site, scope):
    assert candidate.index.equals(anchor.index)
    energy = candidate.observed_j
    np.testing.assert_array_equal(energy, anchor.observed_j)
    nll_gain = anchor.nll_mass - candidate.nll_mass
    daily = pd.DataFrame({"energy": energy, "weighted_gain": nll_gain * energy}).groupby(level="date").sum()
    daily["gain_day_sum"] = daily.weighted_gain / daily.energy
    daily["weight_day"] = 1.
    lo, hi = paired_ci(daily, dates, "weighted_gain", "energy")
    lo_d, hi_d = paired_ci(daily, dates, "gain_day_sum", "weight_day")
    summary = {"site": site, "scope": scope, "model": candidate.model.iloc[0],
               "positive_days": len(daily), "events": len(candidate), "energy_j": float(energy.sum()),
               "energy_mass_nll": float((candidate.nll_mass * energy).sum() / energy.sum()),
               "energy_density_nll": float((candidate.nll_density * energy).sum() / energy.sum()),
               "energy_nll_gain": float((nll_gain * energy).sum() / energy.sum()),
               "energy_nll_ci_low": lo, "energy_nll_ci_high": hi,
               "equal_day_nll_gain": float(daily.gain_day_sum.mean()), "equal_day_nll_ci_low": lo_d,
               "equal_day_nll_ci_high": hi_d}
    hits = []
    for budget in BUDGETS:
        column = f"hit_{budget:g}"
        energy_gain = (candidate[column] - anchor[column]) * energy
        daily["capture_gain"] = energy_gain.groupby(level="date").sum()
        a, b = paired_ci(daily, dates, "capture_gain", "energy")
        hits.append({"site": site, "scope": scope, "model": candidate.model.iloc[0], "volume_fraction": budget,
                     "energy_capture": float((candidate[column] * energy).sum() / energy.sum()),
                     "count_share_energy_capture": float((anchor[column] * energy).sum() / energy.sum()),
                     "energy_capture_gain": float(energy_gain.sum() / energy.sum()), "capture_ci_low": a,
                     "capture_ci_high": b, "events_hit": int(candidate[column].sum()),
                     "count_share_events_hit": int(anchor[column].sum()), "total_events": len(candidate)})
    return summary, hits


def check_site(site):
    folder = OUTPUT / site
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(folder / "evaluation_events.csv", dtype={"event_id": str})
    alternate = folder / "equal_day_sensitivity_events.csv"
    if alternate.exists():
        scores = pd.concat([scores, pd.read_csv(alternate, dtype={"event_id": str})], ignore_index=True)
    calendar = pd.read_csv(folder / "calendar.csv")
    eligible = calendar[calendar.split.eq("evaluation")].date
    assert scores.date.isin(eligible).all()
    scores = scores.set_index(["date", "event_id"]).sort_index()
    anchor = scores[scores.model.eq("count_share")]
    assert anchor.index.is_unique and len(anchor) == protocol["evaluation_positive_events"]
    assert anchor.index.get_level_values("date").unique().tolist() == calendar.loc[
        calendar.split.eq("evaluation") & calendar.n_cd.gt(0), "date"].tolist()
    extremes = anchor.nlargest(3, "observed_j").index
    summary, hits = [], []
    for scope, index in (("all", anchor.index), ("without_three_largest_events", anchor.index.difference(extremes))):
        for model in scores.model.unique():
            subset = scores[scores.model.eq(model)]
            data, capture = score_one(subset.loc[index], anchor.loc[index], eligible, site, scope)
            summary.append(data)
            hits.extend(capture)
    return summary, hits


def validation_sensitivity(site):
    data = pd.read_csv(OUTPUT / site / "validation_daily.csv")
    base = data[data.arm.eq("count_share")].set_index("date")
    largest_days = base.energy_j.nlargest(3).index
    summary = []
    for (model, strength), variant in data.groupby(["arm", "strength"], sort=False):
        aligned = variant.set_index("date").loc[base.index]
        np.testing.assert_array_equal(aligned.energy_j, base.energy_j)
        gain = base.loss_times_j - aligned.loss_times_j
        remaining = ~gain.index.isin(largest_days)
        summary.append({"site": site, "model": model, "strength": strength,
                        "energy_weighted_validation_gain": gain.sum() / base.energy_j.sum(),
                        "equal_day_validation_gain": (gain / base.energy_j).mean(),
                        "gain_on_top_three_energy_days": gain.loc[largest_days].sum() / base.loc[largest_days, "energy_j"].sum(),
                        "gain_without_top_three_energy_days": gain[remaining].sum() / base.energy_j[remaining].sum(),
                        "share_of_energy_on_top_three_days": base.loc[largest_days, "energy_j"].sum() / base.energy_j.sum()})
    return summary


def main():
    metrics, capture, validation = [], [], []
    for site in ("6306", "1208"):
        summary, hits = check_site(site)
        metrics.extend(summary)
        capture.extend(hits)
        validation.extend(validation_sensitivity(site))
    for name, records in (("能量分配留后评分", metrics), ("同体积实测能量捕获", capture), ("验证选型敏感性", validation)):
        pd.DataFrame(records).to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(name, len(records))


if __name__ == "__main__":
    main()
