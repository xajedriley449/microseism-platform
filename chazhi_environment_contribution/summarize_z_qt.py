"""Assemble retrospective count, location and joint score contrasts."""

import numpy as np
import pandas as pd

from count_attribution import poisson_nll
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, as_days
from spatial_attribution import intervals
from trial_z_qt_space import summarize as summarize_space

OUTPUT = HERE / "results_z_qt"


def joint_site(site, count, events):
    daily = count[count.site.eq(site) & count.scenario.eq("main9") & count.fold.eq("frozen")].sort_values("date")
    spatial = events[events.fold.eq("final")]
    assert daily.date.is_unique and spatial.date.isin(daily.date).all()
    by_day = spatial.groupby("date", sort=True)
    date_counts = daily.date.map(by_day.size()).fillna(0).astype(int)
    np.testing.assert_array_equal(date_counts, daily.n_cd)
    dates = as_days(daily.date)
    base_count_loss = poisson_nll(daily.n_cd.to_numpy(), daily.existing.to_numpy())
    reference = daily.date.map(by_day.nll_existing.sum()).fillna(0).to_numpy()
    cases = {"Z_count": ("Z", "existing"), "Qt_count": ("Qt", "existing"),
             "Z_location": ("existing", "Z_direct"), "Qt_location": ("existing", "Qt_direct"),
             "Z_both_heads": ("Z", "Z_direct"), "Qt_both_heads": ("Qt", "Qt_direct"),
             "Z_plus_Qt_both_heads": ("Z+Qt", "Z+Qt_direct"),
             "validation_selected_heads": ("validation_selected", "selected_direct")}
    rows = []
    for name, (count_arm, position_arm) in cases.items():
        count_gain = base_count_loss - poisson_nll(daily.n_cd.to_numpy(), daily[count_arm].to_numpy())
        spatial_gain = reference - daily.date.map(by_day[f"nll_{position_arm}"].sum()).fillna(0).to_numpy()
        gain = count_gain + spatial_gain
        lo, hi = intervals(gain[:, None], dates)
        rows.append({"site": site, "threshold_j": THRESHOLDS[site], "candidate": name, "count_arm": count_arm,
                     "space_arm": position_arm, "days": len(daily), "events": len(spatial),
                     "count_gain_nats_per_day": count_gain.mean(), "space_gain_nats_per_day": spatial_gain.mean(),
                     "joint_gain_nats_per_day": gain.mean(), "gain_ci_low": lo[0], "gain_ci_high": hi[0]})
    return pd.DataFrame(rows)


def main():
    count = pd.read_csv(OUTPUT / "count/count_forecasts.csv", dtype={"site": str})
    count_summary = pd.read_csv(OUTPUT / "count/count_summary.csv", dtype={"site": str})
    space, joint, support = [], [], []
    for site, threshold in THRESHOLDS.items():
        folder = OUTPUT / "space" / site
        event = pd.read_csv(folder / "event_scores.csv", dtype={"site": str})
        assert event.threshold_j.eq(threshold).all()
        assert not event.duplicated(["fold", "date", "event_on_day"]).any()
        rolling = event[event.fold.str.startswith("rolling_")].sort_values(["date", "event_on_day"]).copy()
        assert not rolling.duplicated(["date", "event_on_day"]).any()
        if not rolling.empty:
            rolling["fold"] = "rolling_all"
        space.append(summarize_space(site, pd.concat([event, rolling], ignore_index=True)))
        joint.append(joint_site(site, count, event))
        coverage = pd.read_csv(folder / "support.csv", dtype={"site": str})
        coverage = coverage.groupby(["site", "phase"], as_index=False).agg(
            events=("events", "sum"), positive_days=("date", "nunique"),
            z_target_support=("z_target_support", "sum"), qt_target_support=("qt_target_support", "sum"),
            z_mass_support=("z_mass_support", "mean"), qt_mass_support=("qt_mass_support", "mean"))
        support.append(coverage)
    all_space = pd.concat(space, ignore_index=True)
    report_count = count_summary[count_summary.scenario.eq("main9") & count_summary.subset.eq("all")
                                 & count_summary.block_days.eq(14) & count_summary.stage.isin(["frozen", "rolling_all"])]
    for name, data in (("定位配对汇总", all_space), ("次数配对汇总", report_count),
                       ("定位支持覆盖", pd.concat(support, ignore_index=True)),
                       ("次日联合概率评分", pd.concat(joint, ignore_index=True))):
        data.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(name, len(data))


if __name__ == "__main__":
    main()
