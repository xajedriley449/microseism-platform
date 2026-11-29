"""Check whether issue-known advance state improves Gaussian location widths."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chazhi_st_multiworkface_relative"))
from data import load_site
from model import RelativeGaussian, physical_uniform
from run_transfer import fit_source, frame_on


OUT = HERE / "gaussian"
SOURCE_CUTOFF = "2021-12-31"
AREA_BUDGETS = (0.01, 0.025, 0.05, 0.10)
MAX_LOG_WIDTH_CHANGE = np.log(1.5)
ZERO_ADVANCE_TOLERANCE = 0.01


def state_labels(advance):
    day, _, week = np.asarray(advance, dtype=float).T
    known_day = np.isfinite(day)
    no_move = known_day & (day < ZERO_ADVANCE_TOLERANCE)
    steady = no_move & np.isfinite(week) & (week < ZERO_ADVANCE_TOLERANCE)
    return np.select(
        [steady, no_move & np.isfinite(week), no_move, known_day & (day < 1.5), known_day],
        ["prior_7d_zero", "d2_zero_after_advance", "d2_zero_week_unknown", "d2_slow", "d2_advancing"],
        default="d2_unknown",
    )


def raw_features(advance):
    day, _, week = np.asarray(advance, dtype=float).T
    previous = np.maximum(week - day, 0) / 6
    zero_week = np.where(np.isfinite(week), week < ZERO_ADVANCE_TOLERANCE, np.nan)
    return np.column_stack((np.log1p(np.maximum(day, 0)), np.log1p(previous), zero_week))


@dataclass(frozen=True)
class StateWidth:
    coefficients: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray

    def design(self, advance):
        raw = raw_features(np.atleast_2d(advance))
        standardized = np.clip((raw - self.feature_mean) / self.feature_scale, -2.5, 2.5)
        return np.column_stack((np.ones(len(raw)), np.nan_to_num(standardized)))[:, :len(self.coefficients)]

    def widths(self, base, advance):
        shift = self.design(advance) @ self.coefficients
        return np.asarray(base.scales)[None, :] * np.exp(MAX_LOG_WIDTH_CHANGE * np.tanh(shift))


def interval_mass(lo, hi):
    return np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))


def source_samples(site):
    train = site.eligible & site.strict & (site.dates <= SOURCE_CUTOFF)
    known_frame = np.isfinite(site.face_x) & np.isfinite(site.y_width)
    ids = np.flatnonzero(train[site.event_day] & known_frame[site.event_day] & (site.event_energy >= 10_000))
    day, cells = site.event_day[ids], site.event_cells[ids]
    x, y = site.edges
    local = np.zeros((len(ids), 2, 2))
    local[:, 0, 0], local[:, 0, 1] = x[cells[:, 0]] - site.face_x[day], x[cells[:, 0] + 1] - site.face_x[day]
    local[:, 1, 0] = (y[cells[:, 1]] - site.y_center[day]) / site.y_width[day]
    local[:, 1, 1] = (y[cells[:, 1] + 1] - site.y_center[day]) / site.y_width[day]
    extent = np.zeros_like(local)
    extent[:, 0, 0], extent[:, 0, 1] = x[0] - site.face_x[day], x[-1] - site.face_x[day]
    extent[:, 1, 0] = (y[0] - site.y_center[day]) / site.y_width[day]
    extent[:, 1, 1] = (y[-1] - site.y_center[day]) / site.y_width[day]
    background = physical_uniform(site.edges)[cells[:, 0], cells[:, 1]]
    return day, local, extent, background, train


def fit_widths(site, base):
    day, local, extent, background, training = source_samples(site)
    training_features = raw_features(site.advance[training])
    mean = np.nanmean(training_features, axis=0)
    scale = np.maximum(np.nanstd(training_features, axis=0), 0.25)
    results = {}
    nll = {}
    for label, dim in (("fixed", 1), ("refit", 1), ("state", 4)):
        zero = np.zeros((dim, 2))
        design = StateWidth(zero, mean, scale).design(site.advance[day])

        def loss(flat, penalty=True):
            coef = flat.reshape(dim, 2)
            shift = MAX_LOG_WIDTH_CHANGE * np.tanh(design @ coef)
            width = np.asarray(base.scales)[None, :] * np.exp(shift)
            boundaries = (local - np.asarray(base.means)[None, :, None]) / width[..., None]
            trunc = (extent - np.asarray(base.means)[None, :, None]) / width[..., None]
            mass = interval_mass(boundaries[..., 0], boundaries[..., 1]).prod(axis=1)
            mass /= interval_mass(trunc[..., 0], trunc[..., 1]).prod(axis=1)
            probability = (1 - base.uniform_fraction) * mass + base.uniform_fraction * background
            regularization = 0.02 * (coef[0] ** 2).sum() + 0.15 * (coef[1:] ** 2).sum() if penalty else 0
            return -np.log(probability).mean() + regularization

        coefficients = zero
        if label != "fixed":
            fit = minimize(loss, zero.ravel(), method="L-BFGS-B", options={"ftol": 1e-13})
            if not fit.success:
                raise RuntimeError(f"Width fit failed: {fit.message}")
            coefficients = fit.x.reshape(dim, 2)
        results[label] = StateWidth(coefficients, mean, scale)
        nll[label] = loss(coefficients.ravel(), penalty=False)
    return results, nll


def ranked_field(mass, area, cells):
    x_count = mass.shape[0]
    # Match the archived area metric's stable Y-then-X ordering for ties.
    mass_flat, area_flat = mass.T.ravel(), area.T.ravel()
    order = np.argsort(-(mass_flat / area_flat), kind="stable")
    acc_area = np.cumsum(area_flat[order])
    acc_mass = np.cumsum(mass_flat[order])
    pos = np.empty(len(order), dtype=int)
    pos[order] = np.arange(len(order))
    event_ranks = pos[cells[:, 1] * x_count + cells[:, 0]]
    precedes = np.where(event_ranks > 0, acc_area[np.maximum(event_ranks - 1, 0)], 0)
    percentiles = [acc_area[min(np.searchsorted(acc_mass, q), len(order) - 1)] for q in (0.5, 0.8)]
    return precedes, acc_area[event_ranks], percentiles


def evaluate(site, base, models):
    if site.name == "6306":
        test = site.eligible & site.strict & (site.split == "evaluation")
    else:
        test = site.eligible & (site.dates > SOURCE_CUTOFF)
    states = state_labels(site.advance)
    area = np.multiply.outer(np.diff(site.edges[0]), np.diff(site.edges[1]))
    total_area = area.sum()
    uniform = physical_uniform(site.edges)
    cd = np.flatnonzero(site.event_energy >= 10_000)
    by_day = pd.Series(cd).groupby(site.event_day[cd]).apply(list).to_dict()
    day_rows, event_rows = [], []
    for i in np.flatnonzero(test):
        engineering = frame_on(site, i)
        ids = np.array(by_day.get(i, []), dtype=int)
        cells = site.event_cells[ids]
        for name, model in models.items():
            width = model.widths(base, site.advance[i])[0]
            mass = uniform if engineering is None else RelativeGaussian(base.means, tuple(width), base.transverse,
                                                                          base.uniform_fraction).field(site.edges, engineering)
            preceding, through, (area50, area80) = ranked_field(mass, area, cells)
            identity = {"site": site.name, "model": name, "date": site.dates[i], "archival_period": site.split[i],
                        "lagged_state": states[i], "has_front": engineering is not None}
            day_rows.append({**identity, "target_count": len(cells), "d2_m": site.advance[i, 0],
                             "week_to_d2_m": site.advance[i, 2], "sigma_x_m": width[0],
                             "sigma_y_fraction": width[1], "sigma_y_m": np.nan if engineering is None else width[1] * engineering.width,
                             "area_50pct_mass_m2": area50, "area_80pct_mass_m2": area80, "total_grid_area_m2": total_area})
            mass_nll = -np.log(mass[tuple(cells.T)])
            for event, before, included, nll in zip(ids, preceding, through, mass_nll, strict=True):
                hits = {f"hit_{100 * fraction:g}pct": int(before < total_area * fraction) for fraction in AREA_BUDGETS}
                event_rows.append({**identity, "event_id": site.event_id[event], "mass_nll": nll,
                                   "area_before_event_m2": before, "area_with_event_m2": included, **hits})
    return pd.DataFrame(day_rows), pd.DataFrame(event_rows)


def summarize(days, events):
    summary = []
    for (site, model), daily in days.groupby(["site", "model"], sort=False):
        labels = events[events.site.eq(site) & events.model.eq(model)]
        subsets = {"all": daily, "with_front": daily[daily.has_front],
                   **{f"state_{state}": rows for state, rows in daily.groupby("lagged_state")}}
        if site == "1208":
            subsets.update({"standard_apr_jul_2023": daily[daily.archival_period.eq("evaluation")],
                            "sos_verified_zero_advance_window": daily[daily.date.between("2023-08-01", "2023-09-26")]})
        for subset, frame in subsets.items():
            target = labels[labels.date.isin(frame.date)]
            row = {"site": site, "model": model, "subset": subset, "days": len(frame), "events": len(target),
                   "mass_nll": target.mass_nll.mean(), "median_sigma_x_m": frame.sigma_x_m.median(),
                   "median_sigma_y_m": frame.sigma_y_m.median(),
                   "median_50pct_probability_area_m2": frame.area_50pct_mass_m2.median(),
                   "median_80pct_probability_area_m2": frame.area_80pct_mass_m2.median()}
            for fraction in AREA_BUDGETS:
                metric = f"hit_{100 * fraction:g}pct"
                row[metric] = int(target[metric].sum())
            for fraction in (0.5, 0.8):
                position = int(np.ceil(fraction * len(target))) - 1
                row[f"area_for_{100 * fraction:g}pct_events_m2"] = (
                    np.partition(target.area_with_event_m2.to_numpy(), position)[position] if len(target) else np.nan)
            summary.append(row)
    return pd.DataFrame(summary)


def paired_blocks(events):
    metrics = ("mass_nll", "hit_1pct", "hit_2.5pct", "hit_5pct", "hit_10pct")
    rows = []
    for site, all_labels in events.groupby("site"):
        scopes = {"all": all_labels}
        if site == "1208":
            scopes["standard_apr_jul_2023"] = all_labels[all_labels.archival_period.eq("evaluation")]
        for scope, labels in scopes.items():
            labels = labels.sort_values(["date", "event_id"])
            for reference, mode in (("fixed", "refit"), ("fixed", "state"), ("refit", "state")):
                ref = labels[labels.model.eq(reference)].set_index(["date", "event_id"])
                model = labels[labels.model.eq(mode)].set_index(["date", "event_id"])
                pd.testing.assert_index_equal(model.index, ref.index)
                delta = model[list(metrics)] - ref[list(metrics)]
                dates = pd.to_datetime(ref.index.get_level_values("date"))
                blocks = np.asarray((dates - dates.min()).days // 14)
                for metric in metrics:
                    cells = delta[metric].groupby(blocks).agg(["sum", "size"]).to_numpy()
                    draw = np.random.default_rng(63061208).integers(len(cells), size=(5000, len(cells)))
                    summed, sizes = cells[draw].sum(axis=1).T
                    low, high = np.quantile(summed / sizes, [0.025, 0.975])
                    rows.append({"site": site, "subset": scope, "reference": reference, "model": mode, "metric": metric,
                                 "delta": delta[metric].mean(), "q025": low, "q975": high, "blocks": len(cells)})
    return pd.DataFrame(rows)


def plot_same_front(source, base, state):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.colors import LogNorm

    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    day = int(np.flatnonzero(source.dates == "2023-06-09")[0])
    frame = frame_on(source, day)
    examples = [("近七个报告日均为零进尺", [0, 0, 0]), ("最近一天推进 3 m，七天推进 21 m", [3, 9, 21])]
    predicted = []
    for title, advance in examples:
        sigma = tuple(state.widths(base, np.asarray(advance))[0])
        mass = RelativeGaussian(base.means, sigma, base.transverse, base.uniform_fraction).field(source.edges, frame)
        predicted.append((title, sigma, mass))
    x_edges, y_edges = source.edges
    xx = (x_edges[:-1] + x_edges[1:]) / 2
    yy = (y_edges[:-1] + y_edges[1:]) / 2
    area = np.multiply.outer(np.diff(x_edges), np.diff(y_edges))
    maximum = max(np.max(mass) for _, _, mass in predicted)
    layout = plt.figure(figsize=(10.6, 4.8), layout="constrained")
    grid = layout.add_gridspec(2, 3, width_ratios=[1, 1, 0.045], height_ratios=[1, 0.11])
    layout.suptitle("6306　|　固定推进线位置，只改变已知采动状态", x=0.05, ha="left", fontsize=17)
    for index, (title, sigma, mass) in enumerate(predicted):
        axis = layout.add_subplot(grid[0, index])
        color = axis.pcolormesh(x_edges, y_edges, mass.T, shading="flat", cmap="magma",
                               norm=LogNorm(vmin=maximum / 130, vmax=maximum), rasterized=True)
        density = mass / area
        order = np.argsort(-density.ravel())
        cdf = mass.ravel()[order].cumsum()
        levels = [density.ravel()[order[np.searchsorted(cdf, f)]] for f in (0.8, 0.5)]
        axis.contour(xx, yy, density.T, levels=levels, colors=["#7bcecb", "#f3f7f0"], linewidths=[1.2, 1.2])
        axis.axvline(frame.front_x, linestyle="--", color="#ffffff", alpha=0.75, linewidth=1.1)
        axis.set_title(f"{title}\n轴向 σ {sigma[0]:.0f} m　横向 σ {sigma[1] * frame.width:.0f} m", loc="left", fontsize=10.5)
        axis.set_xlim(max(x_edges[0], frame.front_x - 500), min(x_edges[-1], frame.front_x + 500))
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("工作面局部 X（m）")
        if index == 0:
            axis.set_ylabel("工作面局部 Y（m）")
    bar = layout.colorbar(color, cax=layout.add_subplot(grid[0, 2]), extend="min")
    bar.set_label("给定发生一次 C+D 时的 5 m 网格概率", fontsize=9)
    note = layout.add_subplot(grid[1, :])
    note.set_axis_off()
    note.text(0.01, 0.5, "虚线为同一推进前缘。白色和青色轮廓依次包含 50% 和 80% 的条件位置概率。",
              va="center", fontsize=10)
    layout.savefig(OUT / "same_front_state_widths.png", dpi=175, facecolor="white")
    plt.close(layout)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source, target = load_site("6306"), load_site("1208")
    source_params, _, _, packet = fit_source(source)
    base = source_params["relative_width"]
    width_models, source_nll = fit_widths(source, base)
    a, e_a = evaluate(source, base, width_models)
    b, e_b = evaluate(target, base, width_models)
    days, events = pd.concat([a, b], ignore_index=True), pd.concat([e_a, e_b], ignore_index=True)
    scores = summarize(days, events)
    days.to_csv(OUT / "daily_shape.csv", index=False)
    events.to_csv(OUT / "event_shape.csv", index=False)
    scores.to_csv(OUT / "summary.csv", index=False)
    paired_blocks(events).to_csv(OUT / "paired_14d.csv", index=False)
    states = {"zero_prior_seven": [0, 0, 0], "paused_after_advance": [0, 3, 10],
              "slow_1m": [1, 3, 10], "advancing_3m": [3, 9, 21], "advancing_5m": [5, 15, 35]}
    profile = []
    for label, adv in states.items():
        for name, m in width_models.items():
            sx, sy = m.widths(base, np.asarray(adv))[0]
            profile.append({"input_state": label, "model": name, "d2_m": adv[0], "week_to_d2_m": adv[2],
                            "sigma_x_m": sx, "sigma_y_fraction": sy, "sigma_y_for_260m_face_m": sy*260})
    pd.DataFrame(profile).to_csv(OUT / "counterfactual_widths.csv", index=False)
    plot_same_front(source, base, width_models["state"])
    (OUT / "protocol.json").write_text(json.dumps({
        "training_source": packet, "available_features": ["log(1+D−2 daily advance)",
            "log(1+average prior six daily advances)", "past seven reported zero indicator"],
        "forecast_target": "Conditional XY position of one C+D event at ≥10000 J, independent occurrence/count model",
        "state_clock": "D−2 valid engineering records through D−8. A lagged zero state does not establish target-day stop.",
        "fixed_arm": "Reuse source moment-estimated mean and scale; shift the field with the front",
        "refit_arm": "Reestimate global width only; same state-independent means, grid, floor, and cutoff",
        "state_arm": "Width depends on three known advance covariates; tanh caps sigma at 2/3 to 1.5 times the fixed sigma",
        "penalty": "Intercept width coefficients ridge weight 0.02, state coefficients ridge weight 0.15 in mean event NLL",
        "source_training_mass_nll": source_nll,
        "parameters": {m: {k: v.tolist() for k, v in asdict(p).items()} for m, p in width_models.items()},
        "test_sets": ["6306 strict temporal evaluation", "1208 all same-day SOS reconciliation", "1208 Apr-Jul standard"],
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(scores[scores.subset.isin(["all", "standard_apr_jul_2023"])].to_string(index=False))


if __name__ == "__main__":
    main()
