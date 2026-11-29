"""Replace the carried-forward Zhao front with a past-only D-day estimate."""

import numpy as np
import pandas as pd

from fields import Fields
from run_experiment import evaluate, fit_site, save
from site_data import HERE, as_days, load_site
from spatial_attribution import intervals

BASE = HERE / "results_5000"
OUTPUT = BASE / "forecast_mining"


class ForecastFrontFields(Fields):
    def front(self, day):
        last, source_day = super().front(day)
        if last is None:
            return last, source_day
        # Use a seven-day endpoint change on the daily register, or the
        # preceding snapshot when only dated survey lines exist.
        k = np.searchsorted(self.ordinal, source_day)
        prior_day = source_day - 7 if self.site.name == "7304" else source_day - 1
        j = np.searchsorted(self.ordinal, prior_day, side="right") - 1
        if j < 0 or self.midpoint.loc[source_day] <= self.midpoint.loc[self.ordinal[j]]:
            return last, source_day
        speed = (last - self.endpoint[j]) / (source_day - self.ordinal[j])
        return last + (day - source_day) * speed, source_day


def front_audit(field, data):
    observed = dict(zip(field.ordinal, field.endpoint, strict=True))
    rows = []
    for row in data.itertuples(index=False):
        old, day = Fields.front(field, row.day)
        new, source = field.front(row.day)
        if old is None:
            continue
        assert day == source <= row.day - 2
        shift = np.linalg.norm((old - new).reshape(2, 2), axis=1).mean()
        audit = {"date": row.date, "source_lag_days": row.day - day, "mean_endpoint_shift_m": shift}
        if row.day in observed:
            actual = observed[row.day]
            audit.update(persistence_mean_endpoint_error_m=np.linalg.norm((old - actual).reshape(2, 2), axis=1).mean(),
                         forecast_mean_endpoint_error_m=np.linalg.norm((new - actual).reshape(2, 2), axis=1).mean())
        rows.append(audit)
    return rows


def check_site(site):
    field = ForecastFrontFields(load_site(site, 5000, zhaolou_local=True))
    _, _, data, new_betas, fit = fit_site(field)
    with np.load(BASE / "spatial_weights.npz") as archive:
        masks_without_mining = slice(0, None, 2)
        np.testing.assert_array_equal(new_betas[:, masks_without_mining], archive[site][:, masks_without_mining])
    data = data[data.split.eq("evaluation")]
    scored = evaluate(field, data, new_betas, {})
    events = pd.DataFrame(scored["spatial_event_scores"])
    old = pd.read_csv(BASE / site / "spatial_event_scores.csv")
    keys = ["date", "event_on_day", "voxel_id"]
    old_loss = old.pivot(index=keys, columns="mask", values="mass_nll")
    new_loss = events.pivot(index=keys, columns="mask", values="mass_nll")
    pd.testing.assert_index_equal(old_loss.index, new_loss.index)
    np.testing.assert_allclose(old_loss.iloc[:, ::2], new_loss.iloc[:, ::2], atol=1e-7)
    mining_alone, mining_with_others = 1, 31
    gain = old_loss[[mining_alone, mining_with_others]].to_numpy() - new_loss[[mining_alone, mining_with_others]].to_numpy()
    before = pd.read_csv(BASE / site / "spatial_event_shapley.csv").set_index(keys[:2]).sort_index()
    after = pd.DataFrame(scored["spatial_event_shapley"]).set_index(keys[:2]).sort_index()
    daily_gain = np.column_stack([gain, after.mining - before.mining])
    low, high = intervals(daily_gain, as_days(before.index.get_level_values("date")))
    comparison = pd.DataFrame({"metric": ["mining_alone", "all_groups", "mining_shapley"],
                               "paired_gain": daily_gain.mean(axis=0), "paired_ci_low": low, "paired_ci_high": high})
    items = {key: scored[key] for key in ("spatial_metrics", "spatial_shapley", "spatial_event_scores")}
    save(site, {**items, "fit_spatial": fit, "paired_comparison": comparison,
                "front_forecast_audit": front_audit(field, data)}, OUTPUT)
    print(site, comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    for workface in ("7303", "7304"):
        check_site(workface)
