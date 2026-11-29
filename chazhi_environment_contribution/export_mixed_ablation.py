"""Export paired group ablations for the selected workface-specific thresholds."""

import numpy as np
import pandas as pd

from count_attribution import ENVIRONMENT_GROUPS, _blocks, _mean_and_interval, poisson_nll
from fields import GROUPS
from site_data import HERE, as_days
from spatial_attribution import intervals


THRESHOLDS = {"6306": 10000, "1208": 10000, "7303": 5000, "7304": 5000}
COMPARISONS = ("standalone", "last_in")


def contrasts(groups, group):
    flag = 1 << groups.index(group)
    full = (1 << len(groups)) - 1
    return zip(COMPARISONS, ((0, flag), (full ^ flag, full)), strict=True)


def arms(metrics, reference, with_group):
    return {"reference_arm": metrics.at[reference, "arm"], "with_group_arm": metrics.at[with_group, "arm"]}


def count_rows(folder, context, forecasts):
    metrics = pd.read_csv(folder / "count_metrics.csv").set_index("mask").sort_index()
    available = pd.read_csv(folder / "count_shapley.csv").set_index("group").available_predictors
    count = forecasts.n_cd.to_numpy()[:, None]
    predicted = forecasts[metrics.arm.to_list()].to_numpy()
    assert np.isfinite(predicted).all() and (predicted > 0).all()
    losses = poisson_nll(count, predicted)
    errors = np.abs(predicted - count)
    np.testing.assert_allclose(losses.mean(axis=0), metrics.evaluation_nll, atol=2e-6, rtol=0)
    np.testing.assert_allclose(errors.mean(axis=0), metrics.evaluation_mae, atol=2e-6, rtol=0)
    blocks, draws = _blocks(as_days(forecasts.index), 14, 1000, 42)

    for group in GROUPS:
        if group not in ENVIRONMENT_GROUPS:
            for comparison in COMPARISONS:
                yield {**context, "group": group, "comparison": comparison, "status": "not_in_count_model"}
            continue
        status = "estimated" if available[group] else "no_variable_predictors"
        for comparison, (reference, with_group) in contrasts(ENVIRONMENT_GROUPS, group):
            gain, low, high = _mean_and_interval(losses[:, reference] - losses[:, with_group], blocks, draws)
            if comparison == "standalone":
                saved = metrics.loc[with_group, ["nll_gain_vs_baseline", "gain_ci_low", "gain_ci_high"]].astype(float)
                np.testing.assert_allclose([gain, low, high], saved, atol=2e-6, rtol=0)
            reference_mae, with_group_mae = errors[:, [reference, with_group]].mean(axis=0)
            yield {**context, "group": group, "comparison": comparison, "status": status,
                   "available_predictors": available[group], **arms(metrics, reference, with_group),
                   "reference_nll": losses[:, reference].mean(), "with_group_nll": losses[:, with_group].mean(),
                   "nll_gain": gain, "gain_ci_low": low, "gain_ci_high": high,
                   "reference_mae": reference_mae, "with_group_mae": with_group_mae,
                   "mae_gain": reference_mae - with_group_mae}


def spatial_rows(folder, context, forecasts):
    metrics = pd.read_csv(folder / "spatial_metrics.csv").set_index("mask").sort_index()
    events = pd.read_csv(folder / "spatial_event_scores.csv")
    scores = events.pivot(index=["date", "event_on_day", "voxel_id"], columns="mask", values=["mass_nll", "hit_1pct"])
    assert scores.columns.get_level_values("mask").unique().tolist() == metrics.index.to_list()
    assert scores.notna().all().all()
    event_counts = scores.groupby(level="date").size()
    np.testing.assert_array_equal(event_counts.index, forecasts.index[forecasts.n_cd.gt(0)])
    np.testing.assert_array_equal(event_counts, forecasts.loc[event_counts.index, "n_cd"])
    loss = scores.mass_nll
    hits = scores.hit_1pct.sum().astype(int)
    np.testing.assert_allclose(loss.mean(), metrics.mass_nll, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(hits, metrics.hit_1pct)
    event_days = as_days(loss.index.get_level_values("date"))

    for group in GROUPS:
        for comparison, (reference, with_group) in contrasts(GROUPS, group):
            paired_gain = (loss[reference] - loss[with_group]).to_numpy()[:, None]
            gain = paired_gain.mean()
            (low,), (high,) = intervals(paired_gain, event_days)
            if comparison == "standalone":
                saved = metrics.loc[with_group, ["nll_gain_vs_baseline", "gain_ci_low", "gain_ci_high"]].astype(float)
                np.testing.assert_allclose([gain, low, high], saved, atol=2e-6, rtol=0)
            yield {**context, "group": group, "comparison": comparison, **arms(metrics, reference, with_group),
                   "reference_nll": loss[reference].mean(), "with_group_nll": loss[with_group].mean(),
                   "nll_gain": gain, "gain_ci_low": low, "gain_ci_high": high,
                   "reference_hits_1pct": hits[reference], "with_group_hits_1pct": hits[with_group],
                   "hit_delta_1pct": hits[with_group] - hits[reference]}


def main():
    spatial, count = [], []
    for site, threshold in THRESHOLDS.items():
        folder = HERE / ("results" if threshold == 10000 else "results_5000") / site
        forecasts = pd.read_csv(folder / "count_forecast.csv", index_col="date")
        forecasts = forecasts.loc[forecasts.split.eq("evaluation")].sort_index()
        assert forecasts.index.is_unique
        context = {"site": site, "threshold_j": threshold, "evaluation_days": len(forecasts),
                   "target_events": int(forecasts.n_cd.sum())}
        spatial.extend(spatial_rows(folder, context, forecasts))
        count.extend(count_rows(folder, context, forecasts))

    output = HERE / "results_mixed"
    output.mkdir(exist_ok=True)
    for filename, rows in (("空间单组与边际消融.csv", spatial), ("次数单组与边际消融.csv", count)):
        table = pd.DataFrame(rows).convert_dtypes()
        assert len(table) == len(THRESHOLDS) * len(GROUPS) * len(COMPARISONS)
        assert not table.duplicated(["site", "group", "comparison"]).any()
        table.to_csv(output / filename, index=False, encoding="utf-8-sig")
        print(f"{filename} {len(table)}")


if __name__ == "__main__":
    main()
