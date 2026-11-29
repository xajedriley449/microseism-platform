"""Audit and compare the 5,000 J ablations against the archived 10,000 J run."""

import numpy as np
import pandas as pd

from count_attribution import ENVIRONMENT_GROUPS, poisson_nll
from fields import GROUPS
from site_data import HERE, ROOT, SITES, as_days, load_site
from spatial_attribution import intervals, shapley_by_observation

ORIGINAL = HERE / "results"
NEW = HERE / "results_5000"
ZHAO = ("7303", "7304")
TRANSFER = "frozen_source_transfer"
LOCAL = "site_heldout"


def read(directory, name):
    return pd.read_csv(directory / f"{name}.csv", dtype={"site": str})


def score_run(folder, site, threshold_j, mode):
    spatial = read(folder, "spatial_metrics").set_index("mask").sort_index()
    spatial_phi = read(folder, "spatial_shapley")
    count_name = "count" if mode == LOCAL else "count_transfer"
    count = read(folder, f"{count_name}_metrics").set_index("mask").sort_index()
    count_phi = read(folder, f"{count_name}_shapley")
    joint = read(folder, "joint_daily_scores").pivot(index="date", columns="mask", values="joint_nll")
    target = read(folder, "forecast_count_fixed").set_index("date").loc[joint.index]
    data = load_site(site, threshold_j, zhaolou_local=mode == LOCAL)
    scored = data.days if mode == TRANSFER else data.days[data.days.split.eq("evaluation")]
    scored = scored.set_index("date")
    pd.testing.assert_index_equal(joint.index, scored.index)
    np.testing.assert_array_equal(scored.n_cd, target.n_cd)
    np.testing.assert_array_equal(spatial.events, int(target.n_cd.sum()))
    assert list(spatial.index) == list(range(32)) and list(count.index) == list(range(16))
    assert joint.notna().all().all()
    np.testing.assert_allclose(spatial_phi.shapley_nll_gain.sum(), spatial.loc[31, "nll_gain_vs_baseline"], atol=2e-6)

    count_nll = "evaluation_nll" if mode == LOCAL else "nll"
    count_mae = "evaluation_mae" if mode == LOCAL else "mae"
    full_count_gain = count.loc[0, count_nll] - count.loc[15, count_nll]
    np.testing.assert_allclose(count_phi.shapley_nll_gain.sum(), full_count_gain, atol=2e-6)
    forecasts = read(folder, f"{count_name}_forecast" if mode == LOCAL else "count_transfer_forecasts")
    forecasts = forecasts.set_index("date").loc[joint.index]
    np.testing.assert_array_equal(forecasts.n_cd, target.n_cd)
    actual = target.n_cd.to_numpy()[:, None]
    daily_count = poisson_nll(actual, forecasts[["baseline", "full"]].to_numpy())
    np.testing.assert_allclose(daily_count.mean(axis=0), count.loc[[0, 15], count_nll])
    # Replace the fixed count scoring term with the corresponding count arm.
    joint_baseline = joint[0].to_numpy() - target.count_nll_fixed.to_numpy() + daily_count[:, 0]
    joint_full = joint[31].to_numpy() - target.count_nll_fixed.to_numpy() + daily_count[:, 1]
    joint_gain = joint_baseline - joint_full
    joint_lo, joint_hi = intervals(joint_gain[:, None], as_days(joint.index))
    joint_fixed = joint[0] - joint[31]
    meta = {"site": site, "threshold_j": threshold_j, "mode": mode}
    metrics = {**meta, "start": joint.index.min(), "end": joint.index.max(), "days": len(joint),
               "positive_days": int((target.n_cd > 0).sum()), "target_events": int(target.n_cd.sum()),
               "space_full_gain": spatial.loc[31, "nll_gain_vs_baseline"],
               "space_gain_ci_low": spatial.loc[31, "gain_ci_low"],
               "space_gain_ci_high": spatial.loc[31, "gain_ci_high"],
               "hits_1pct_base": spatial.loc[0, "hit_1pct"], "hits_1pct_full": spatial.loc[31, "hit_1pct"],
               "hits_2_5pct_base": spatial.loc[0, "hit_2_5pct"], "hits_2_5pct_full": spatial.loc[31, "hit_2_5pct"],
               "hits_10pct_base": spatial.loc[0, "hit_10pct"], "hits_10pct_full": spatial.loc[31, "hit_10pct"],
               "count_baseline_nll": count.loc[0, count_nll], "count_full_nll": count.loc[15, count_nll],
               "count_gain_ci_low": count.loc[15, "gain_ci_low"], "count_gain_ci_high": count.loc[15, "gain_ci_high"],
               "count_baseline_mae": count.loc[0, count_mae], "count_full_mae": count.loc[15, count_mae],
               "joint_fixed_count_gain": joint_fixed.mean(), "joint_baseline_nll": joint_baseline.mean(),
               "joint_full_nll": joint_full.mean(), "joint_full_gain_ci_low": joint_lo[0],
               "joint_full_gain_ci_high": joint_hi[0]}

    def attribution(frame, table, endpoint, names):
        rows = []
        for row in frame.itertuples(index=False):
            flag = 1 << names.index(row.group)
            gain_key = "nll_gain" if endpoint == "count" and mode == TRANSFER else "nll_gain_vs_baseline"
            full = len(table) - 1
            rows.append({**meta, "endpoint": endpoint, "group": row.group,
                         "available_count_predictors": getattr(row, "available_predictors", np.nan),
                         "shapley_nll_gain": row.shapley_nll_gain, "gain_ci_low": row.gain_ci_low,
                         "gain_ci_high": row.gain_ci_high, "add_to_baseline_gain": table.loc[flag, gain_key],
                         "add_to_other_groups_gain": table.loc[full, gain_key] - table.loc[full ^ flag, gain_key]})
        return rows

    phi = attribution(spatial_phi, spatial, "space", GROUPS)
    phi.extend(attribution(count_phi, count, "count", ENVIRONMENT_GROUPS))
    coverage = read(folder, "environment_coverage")
    lags = as_days(coverage.date) - coverage.front_source_day
    assert len(coverage) == metrics["positive_days"]
    assert lags.dropna().ge(2).all() and (as_days(coverage.date) > coverage.max_history_day).all()
    metrics.update(front_covered_positive_days=int(lags.notna().sum()),
                   front_lag_median_days=lags.median(), trajectory_positive_days=int(coverage.has_trajectory.sum()),
                   surface_positive_days=int(coverage.has_surface.sum()))
    masks = pd.concat([spatial.reset_index().assign(endpoint="space"),
                       count.reset_index().assign(endpoint="count")], ignore_index=True).assign(**meta)
    return metrics, phi, masks


def spatial_rows(folder, mapping):
    event = read(folder, "spatial_event_scores")
    joined = event.merge(mapping, on=["date", "event_on_day"], how="inner", validate="many_to_one")
    keys = ["date", "match_id", "voxel_id"]
    loss = joined.pivot(index=keys, columns="mask", values="mass_nll")
    hits = joined.pivot(index=keys, columns="mask", values="hit_1pct")
    assert len(loss) == len(mapping) and loss.notna().all().all()
    return loss, hits


def matched_spatial(site):
    data = load_site(site, 5000)
    dates = data.days[data.days.split.eq("evaluation")][["date", "day"]]
    events = data.events[data.events.energy_j.ge(5000)].merge(dates, on="day", how="inner")
    events["event_on_day"] = events.groupby("date").cumcount() + 1
    events["match_id"] = np.arange(len(events))
    high = events[events.energy_j.ge(10000)][["date", "event_on_day", "match_id"]].copy()
    old_high = high.copy()
    old_high["event_on_day"] = old_high.groupby("date").cumcount() + 1
    original, original_hits = spatial_rows(ORIGINAL / site, old_high)
    new_high, new_hits = spatial_rows(NEW / site, high)
    pd.testing.assert_index_equal(original.index, new_high.index)
    original_gain = (original[0] - original[31]).to_numpy()
    lower = events[events.energy_j.lt(10000)][["date", "event_on_day", "match_id"]]
    new_lower, lower_hits = spatial_rows(NEW / site, lower)
    subsets = [(10000, "same_10000j_events", original, original_hits),
               (5000, "same_10000j_events", new_high, new_hits),
               (5000, "5000_to_under_10000j_events", new_lower, lower_hits)]
    matched = dates.date
    if site == "1208":
        sos = read(ROOT / "chazhi_1208_new6/data/raw/monitoring", "sos_observation_calendar").set_index("date")
        matched = sos.index[sos.matches_total_count]
        rows = events[events.date.isin(matched)][["date", "event_on_day", "match_id"]]
        subset, hits = spatial_rows(NEW / site, rows)
        subsets.append((5000, "sos_total_count_matched", subset, hits))
    for threshold_j, scope, losses, hits in subsets:
        gain = (losses[0] - losses[31]).to_numpy()
        low, high = intervals(gain[:, None], as_days(losses.index.get_level_values("date")))
        phi = shapley_by_observation(losses.to_numpy()).mean(axis=0)
        scored_days = dates.date.isin(matched).sum() if scope == "sos_total_count_matched" else len(dates)
        row = {"site": site, "train_threshold_j": threshold_j, "scope": scope, "target_events": len(losses),
               "days": scored_days, "positive_days": losses.index.get_level_values("date").nunique(),
               "baseline_nll": losses[0].mean(), "full_nll": losses[31].mean(), "full_gain": gain.mean(),
               "gain_ci_low": low[0], "gain_ci_high": high[0], "hits_1pct_base": hits[0].sum(),
               "hits_1pct_full": hits[31].sum()}
        if threshold_j == 5000 and scope == "same_10000j_events":
            paired = gain - original_gain
            lo, hi = intervals(paired[:, None], as_days(losses.index.get_level_values("date")))
            row.update(gain_delta_vs_archived=paired.mean(), delta_ci_low=lo[0], delta_ci_high=hi[0])
        yield {**row, **dict(zip(GROUPS, phi, strict=True))}


def main():
    runs, attributions, combinations, cohorts = [], [], [], []
    for site in SITES:
        for threshold in (5000, 10000):
            field = load_site(site, threshold, zhaolou_local=True)
            for phase, days in field.days.groupby("split", sort=False):
                monitored = field.events.day.isin(days.day)
                cohorts.append({"site": site, "threshold_j": threshold, "phase": phase,
                                "start": days.date.min(), "end": days.date.max(), "days": len(days),
                                "positive_days": int(days.n_cd.gt(0).sum()), "target_events": int(days.n_cd.sum()),
                                "all_catalogue_events": int(monitored.sum())})
        old_mode = TRANSFER if site in ZHAO else LOCAL
        cases = [(NEW / site, 5000, LOCAL), (ORIGINAL / site, 10000, old_mode)]
        if site in ZHAO:
            cases.append((NEW / "transfer" / site, 5000, TRANSFER))
        for folder, threshold, mode in cases:
            run, phi, masks = score_run(folder, site, threshold, mode)
            runs.append(run)
            attributions.extend(phi)
            combinations.append(masks)
    tables = {"样本与时间划分": pd.DataFrame(cohorts), "阈值增益对照": pd.DataFrame(runs),
              "环境因子贡献": pd.DataFrame(attributions), "逐组合消融评分": pd.concat(combinations, ignore_index=True),
              "同事件与日报敏感性": pd.DataFrame(row for site in ("6306", "1208") for row in matched_spatial(site))}
    for name, frame in tables.items():
        frame.to_csv(NEW / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(name, len(frame))


if __name__ == "__main__":
    main()
