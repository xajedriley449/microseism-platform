"""Use causal earthquake memory to revise a single XYZ field via matched view margins."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.special import gammaln
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "chazhi_6306_new6"
CACHE = ROOT / "dongtan_multilevel_coupling_20261205/coupling/results_convgru"
MAIN = PROJECT / "results/dongtan_engineering_prior_v3/temporal_forecasts.csv"
EXT = PROJECT / "results/6306_frozen_temporal_extension_v1"
ARMS = ("joint_kde", "xy_only", "xz_yz_given_xy", "all_views", "all_views_rate_gated",
        "all_views_multienergy", "all_views_front_shift")
WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0)
FLOOR = 1e-300


def load():
    archive = pd.read_csv(PROJECT / "data/source/events_local.csv")
    extension = pd.read_csv(EXT / "extension_events_local.csv")
    events = pd.concat([archive, extension], ignore_index=True)
    events["day"] = pd.to_datetime(events["timestamp"].str[:10], format="%Y-%m-%d")
    events = events.loc[events["in_study_domain"] & events["energy_j"].ge(100)].sort_values("day")
    assert not events["event_id"].duplicated().any()
    published = pd.read_csv(MAIN, parse_dates=["day", "asof_day"])
    late = pd.read_csv(EXT / "daily_forecasts.csv", parse_dates=["day", "asof_day"])
    rates = pd.concat([published.loc[published["model"].eq("recent_rate")].rename(columns={"n_obs":"count"}),
                       late.loc[late["model"].eq("cd_recent_rate")].rename(columns={"observed":"count"}).assign(split="extension")])
    rates = rates.loc[rates["threshold_j"].eq(10_000)].set_index("day").sort_index()
    assert rates.index.is_unique and (rates["asof_day"] <= rates.index - pd.Timedelta(days=2)).all()
    # The archived D−2 front proxy is available by validation and evaluation day. On other dates use zero shift.
    return events, rates


def memory(events, day, edges, volume, rates, energy, shifted=False):
    age = (day - events["day"]).dt.days
    subset = events.loc[age.between(2, 60) & events["energy_j"].ge(energy[0]) & events["energy_j"].lt(energy[1])]
    assert subset.empty or subset["day"].max() <= day - pd.Timedelta(days=2)
    physical_x = subset["local_x_m"].to_numpy().copy()
    if shifted and np.isfinite(rates.at[day, "chainage_d2_m"]):
        # Compare the current front with an archived front available no later than each history event day.
        previous = rates["chainage_d2_m"].reindex(subset["day"]).to_numpy()
        shift = np.clip(rates.at[day, "chainage_d2_m"] - previous, 0, 160)
        physical_x += np.nan_to_num(shift, nan=0.0)
    points = (subset["z_m"].to_numpy(), subset["local_y_m"].to_numpy(), physical_x)
    shape = volume.shape
    if subset.empty:
        return volume / volume.sum(), 0
    cells = tuple(np.searchsorted(axis, coord, side="right") - 1 for axis, coord in zip(edges, points))
    inside = np.logical_and.reduce([(0 <= index) & (index < n) for index, n in zip(cells, shape)])
    if not inside.any():
        return volume / volume.sum(), 0
    linear = np.ravel_multi_index(tuple(index[inside] for index in cells), shape)
    decay = np.exp(-(age.loc[subset.index].to_numpy()[inside] - 2) / 21.0)
    histogram = np.bincount(linear, decay, minlength=volume.size).reshape(shape)
    spatial_widths = (15.0, 45.0, 45.0)
    sigma = [width / np.median(np.diff(axis)) for width, axis in zip(spatial_widths, edges)]
    smoothed = gaussian_filter(histogram, sigma=sigma, mode="constant") * volume / np.median(volume)
    daily = 0.98 * smoothed / smoothed.sum() + 0.02 * volume / volume.sum()
    return daily, int(inside.sum())


def marginal_residual(q, memory_field):
    ratios = []
    for axis in range(3):
        ratios.append(np.clip(np.log(memory_field.sum(axis=axis) / q.sum(axis=axis)), -4, 4))
    return ratios[0][None], ratios[1][:, None], ratios[2][:, :, None]


def mass_change(q, effect, weight, arm):
    if weight == 0:
        return q
    if arm == "joint_kde":
        p = (1 - weight) * q + weight * effect
    else:
        p = q * np.exp(weight * effect)
    if arm == "xz_yz_given_xy":
        return p * (q.sum(axis=0) / p.sum(axis=0))[None]
    return p / p.sum()


def projections(p, volume, coords, edges, hits):
    obs = coords
    xy = p.sum(axis=0)
    xz = p.sum(axis=1)
    yz = p.sum(axis=2)
    widths = [np.diff(edge) for edge in edges]
    mass = {"xyz_nll": p[obs] / volume[obs], "xy_nll": xy[obs[1:]] / (widths[1][obs[1]] * widths[2][obs[2]]),
            "z_given_xy_nll": p[obs] / (xy[obs[1:]] * widths[0][obs[0]]),
            "xz_nll": xz[obs[0], obs[2]] / (widths[0][obs[0]] * widths[2][obs[2]]),
            "yz_nll": yz[obs[0], obs[1]] / (widths[0][obs[0]] * widths[1][obs[1]])}
    out = {name: -np.log(np.maximum(value, FLOOR)) for name, value in mass.items()}
    np.testing.assert_allclose(out["xyz_nll"], out["xy_nll"] + out["z_given_xy_nll"], atol=1e-10)
    if hits:
        rank_density = (p / volume).ravel()
        flat = np.ravel_multi_index(obs, volume.shape)
        order = np.argsort(-rank_density, kind="stable")
        rank = np.empty(len(order), dtype=np.int32)
        rank[order] = np.arange(len(order))
        cum = np.cumsum(volume.ravel()[order])
        for percent in (1, 5):
            out[f"hit{percent}"] = rank[flat] < np.searchsorted(cum, cum[-1] * percent / 100, side="right")
    return out


def prepare(q, day, edges, events, volume, rates):
    high, n_high = memory(events, day, edges, volume, rates, (10_000, np.inf))
    low, n_low = memory(events, day, edges, volume, rates, (100, 10_000))
    shift, _ = memory(events, day, edges, volume, rates, (10_000, np.inf), shifted=True)
    blend = 0.6 * high + 0.4 * low if n_low else high
    a, b, c = marginal_residual(q, high)
    pairwise = (a + b + c) / 3
    gate = float(rates.at[day, "mu"]) / (float(rates.at[day, "mu"]) + 0.35)
    effects = {"joint_kde":high, "xy_only":a, "xz_yz_given_xy":(b + c) / 2,
               "all_views":pairwise, "all_views_rate_gated":gate * pairwise,
               "all_views_multienergy":sum(marginal_residual(q, blend)) / 3,
               "all_views_front_shift":sum(marginal_residual(q, shift)) / 3}
    active = {arm: bool(n_high) for arm in ARMS}
    active["all_views_multienergy"] = bool(n_high or n_low)
    return effects, active


def check_joint(scored, rates):
    rows = []
    for split, part in scored.groupby("split"):
        count = rates.loc[rates["split"].eq(split)].copy()
        if split == "validation":
            # Validation has only labels in the spatial scoring subset. Preserve matched daily scoring otherwise.
            continue
        assert count["count"].sum() == len(part.loc[part["arm"].eq("baseline")])
        daily_rate = count["mu"] - count["count"] * np.log(count["mu"]) + gammaln(count["count"] + 1)
        for arm, group in part.groupby("arm"):
            daily_space = group.groupby("day")["xyz_nll"].sum().reindex(count.index, fill_value=0)
            rows.append({"split":split, "arm":arm, "days":len(count), "count_nll":daily_rate.mean(),
                         "space_density_nll_per_day":daily_space.mean(), "joint_ordered_density_nll":(daily_space+daily_rate).mean()})
    return pd.DataFrame(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(CACHE / "axes.npz") as source:
        edges = tuple(source[f"{axis}_edges"] for axis in "zyx")
    widths = [np.diff(edge) for edge in edges]
    volume = widths[0][:, None, None] * widths[1][None, :, None] * widths[2][None, None, :]
    dates = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    fields = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    events, rates = load()
    tune, scored, selection = [], [], None
    for case, raw in zip(dates, fields, strict=True):
        split, day = case["split"], pd.Timestamp(case["date"])
        q = np.maximum(raw.astype(np.float64), FLOOR)
        q /= q.sum()
        event = pd.DataFrame(case["events"]).assign(split=split, day=day)
        coords = tuple(np.asarray(event["cell"].tolist(), dtype=int).T)
        effects, active = prepare(q, day, edges, events, volume, rates)
        if split == "validation":
            for arm in ARMS:
                for w in WEIGHTS:
                    p = mass_change(q, effects[arm], w if active[arm] else 0, arm)
                    nll = -np.log(np.maximum(p[coords] / volume[coords], FLOOR))
                    tune.extend({"arm":arm, "weight":w, "day":day, "nll":float(value)} for value in nll)
        elif selection is None:
            grid = pd.DataFrame(tune)
            ranks = grid.groupby(["arm", "weight"], as_index=False)["nll"].mean()
            ranks.to_csv(out / "validation_scores.csv", index=False)
            selection = ranks.sort_values(["nll", "weight"]).drop_duplicates("arm").set_index("arm")["weight"].to_dict()
            (out / "frozen_weights.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        if selection is not None:
            for arm in ("baseline", *ARMS):
                w = selection.get(arm, 0.0)
                p = mass_change(q, effects.get(arm), w if active.get(arm) else 0.0, arm)
                np.testing.assert_allclose(p.sum(), 1, atol=1e-10, rtol=0)
                if arm == "xz_yz_given_xy":
                    np.testing.assert_allclose(p.sum(axis=0), q.sum(axis=0), atol=1e-13, rtol=0)
                scored.append(event.drop(columns=["position_zyx", "cell"]).assign(
                    arm=arm, weight=w, **projections(p, volume, coords, edges, hits=True)))
    results = pd.concat(scored, ignore_index=True)
    archived = pd.read_csv(CACHE / "event_scores.csv").query("model == 'baseline' and group == 'C+D'")
    truth = archived.set_index("event_id").loc[results.loc[results["arm"].eq("baseline"), "event_id"]]
    baseline = results.loc[results["arm"].eq("baseline")]
    np.testing.assert_allclose(truth["xyz_density_nll"], baseline["xyz_nll"], rtol=0, atol=1e-5)
    for budget in (1, 5):
        np.testing.assert_array_equal(truth[f"hit_{budget}pct"].astype(bool), baseline[f"hit{budget}"])
    slices = pd.concat([results.assign(group="C+D"), results.loc[results["band"].eq(3)].assign(group="D")])
    table = slices.groupby(["split", "group", "arm", "weight"]).agg(
        events=("event_id", "size"), xyz_nll=("xyz_nll", "mean"), xy_nll=("xy_nll", "mean"),
        z_given_xy_nll=("z_given_xy_nll", "mean"), xz_nll=("xz_nll", "mean"), yz_nll=("yz_nll", "mean"),
        hit1=("hit1", "sum"), hit5=("hit5", "sum")).reset_index()
    results.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    table.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    check_joint(results, rates).to_csv(out / "joint_daily_summary.csv", index=False)
    print(table.query("split == 'evaluation' and group == 'C+D'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
