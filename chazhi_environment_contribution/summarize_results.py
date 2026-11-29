"""Consolidate per-site day and event scores without modifying source runs."""

import numpy as np
import pandas as pd

from site_data import HERE, SITES


def main():
    root = HERE / "results"
    metrics, attribution, counts, coverage = [], [], [], []
    for site in SITES:
        folder = root / site
        space = pd.read_csv(folder / "spatial_metrics.csv")
        phi = pd.read_csv(folder / "spatial_shapley.csv")
        joint = pd.read_csv(folder / "joint_daily_scores.csv")
        if set(space["mask"]) != set(range(32)):
            raise ValueError(f"{site} does not contain all 32 spatial combinations")
        full = space[space["mask"].eq(31)].iloc[0]
        np.testing.assert_allclose(phi.shapley_nll_gain.sum(), full.nll_gain_vs_baseline, atol=2e-6)
        paired = joint.groupby("mask").joint_nll.mean().rename("joint_nll_fixed_count")
        metrics.append(space.merge(paired, left_on="mask", right_index=True, validate="one_to_one"))
        attribution.append(phi)
        audit = pd.read_csv(folder / "environment_coverage.csv")
        date = pd.to_datetime(audit.date).to_numpy(dtype="datetime64[D]").astype("int64")
        lag = date - audit.front_source_day
        coverage.append({
            "site": site, "score_days": joint.date.nunique(), "events": int(full.events),
            "event_days": len(audit), "front_event_day_coverage": int(lag.notna().sum()),
            "front_lag_days_median": lag.median(),
            "geology_target_soft_support_day_mean": audit.geology_at_targets.mean(),
        })
        source = site in ("6306", "1208")
        count = pd.read_csv(folder / ("count_metrics.csv" if source else "count_transfer_metrics.csv"))
        if set(count["mask"]) != set(range(16)):
            raise ValueError(f"{site} does not contain all 16 count combinations")
        count["site"] = site
        count["mode"] = "site_heldout" if source else "frozen_source_modifiers"
        counts.append(count)
    tables = {
        "空间组合与联合评分.csv": pd.concat(metrics, ignore_index=True),
        "空间因子贡献.csv": pd.concat(attribution, ignore_index=True),
        "计数消融评分.csv": pd.concat(counts, ignore_index=True),
        "覆盖审计.csv": pd.DataFrame(coverage),
    }
    for filename, frame in tables.items():
        frame.to_csv(root / filename, index=False, encoding="utf-8-sig")
        print(filename, len(frame))


if __name__ == "__main__":
    main()
