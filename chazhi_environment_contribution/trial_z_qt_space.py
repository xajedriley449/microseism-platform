"""Spatial holdouts for causal local catalogue Z and inter-event gap entropy."""

from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial import cKDTree

from fields import Fields, Grid
from run_mixed_strengths import THRESHOLDS, score
from site_data import HERE, as_days, load_site
from spatial_attribution import intervals

OUTPUT = HERE / "results_z_qt" / "space"
RECENT_DAYS = 9
BACKGROUND_DAYS = 60
NEIGHBORHOOD_M = np.array([160., 160., 50.])
MIN_RECENT = 6
MIN_BACKGROUND = 12
RIDGES = (0.03, 0.3, 3.0)
QUADRATURE_N = 1024
CONTROL_NAMES = ("local_recent_count", "z_supported", "qt_supported")
LOCAL_ARMS = {"Z": ("Z",), "Qt": ("Qt",), "Z+Qt": ("Z", "Qt")}
CHANNELS = (*CONTROL_NAMES, "Z", "Qt", "temperature", "global_Z_gate", "global_Qt_gate")


def gap_entropy(values):
    if len(values) < 3 or values[-1] <= values[0]:
        return np.nan
    fractions = np.diff(values) / (values[-1] - values[0])
    positive = fractions[fractions > 0]
    return -float(positive @ np.log(positive)) / np.log(len(fractions))


def standardized_difference(recent, background):
    if len(recent) < MIN_RECENT or len(background) < MIN_BACKGROUND:
        return np.nan
    variance = recent.var(ddof=1) / len(recent) + background.var(ddof=1) / len(background)
    return (background.mean() - recent.mean()) / np.sqrt(variance) if variance > 0 else np.nan


class LocalStatistics:
    def __init__(self, field):
        coarse = Grid(field.site.bounds, steps=(100., 100., 40.))
        self.mapping = coarse.locate(field.grid.query)
        self.centers = coarse.query / NEIGHBORHOOD_M
        use = field.energy > 0
        self.points = field.points[use] / NEIGHBORHOOD_M
        self.time = field.time[use]
        self.log_energy = np.log10(field.energy[use])

    def make(self, day, observation):
        start, middle, end = np.searchsorted(self.time, (day - RECENT_DAYS - BACKGROUND_DAYS, day - RECENT_DAYS, day))
        assert end == 0 or self.time[end - 1] < day
        recent_areas = cKDTree(self.points[middle:end]).query_ball_point(self.centers, 1., return_sorted=True)
        background_areas = cKDTree(self.points[start:middle]).query_ball_point(self.centers, 1., return_sorted=True)
        recent_count = np.fromiter(map(len, recent_areas), dtype=int, count=len(self.centers))
        all_qt = gap_entropy(self.time[middle:end])
        all_z = standardized_difference(self.log_energy[middle:end], self.log_energy[start:middle])
        candidate = np.zeros((len(self.centers), 5), dtype=np.float32)
        candidate[:, 0] = np.log1p(recent_count) / 4
        for index in np.flatnonzero(recent_count >= MIN_RECENT):
            here = np.asarray(recent_areas[index], dtype=np.int64) + middle
            earlier = np.asarray(background_areas[index], dtype=np.int64) + start
            z_value = standardized_difference(self.log_energy[here], self.log_energy[earlier])
            qt = gap_entropy(self.time[here])
            if np.isfinite(z_value):
                candidate[index, 1] = 1
                candidate[index, 3] = np.clip(z_value, -5, 5) / 5
            if np.isfinite(qt):
                candidate[index, 2] = 1
                candidate[index, 4] = qt - all_qt
        masses = np.log(observation.mass.astype(np.float64))
        # A scalar can only change the normalized field through a spatial interaction.
        # This interaction tests whether it predicts a sharper or broader history field.
        contrast = np.clip(masses - np.log(1 / len(masses)), -4., 4.) / 4
        g_z = np.clip(all_z, -5., 5.) / 5 if np.isfinite(all_z) else 0.
        g_qt = 2 * (all_qt - 0.5) if np.isfinite(all_qt) else 0.
        return candidate[self.mapping], (contrast, contrast * g_z, contrast * g_qt), masses


@dataclass
class Sample:
    day: int
    features: np.ndarray
    target_sum: np.ndarray
    n_events: int


def make_observation(field, local, row):
    observation = field.build(row.day)
    assert len(observation.targets) == row.n_cd, row.date
    new_features, gates, masses = local.make(row.day, observation)
    # Use the original three physically distinct inputs as the fixed context.
    core_columns = np.concatenate([field.col_groups[group] for group in ("mining", "geology", "route3")])
    design = np.column_stack([observation.features[:, core_columns], new_features, *gates]).astype(np.float32)
    return observation, design, masses, len(core_columns)


def sample_day(day, mass, features, targets):
    cumulative = np.cumsum(mass, dtype=np.float64)
    cumulative /= cumulative[-1]
    positions = (np.arange(QUADRATURE_N) + np.random.default_rng(day + 23801).random(QUADRATURE_N)) / QUADRATURE_N
    rows = np.searchsorted(cumulative, positions)
    return Sample(day, features[rows], features[targets].sum(axis=0, dtype=np.float64), len(targets))


def fit_arm(train, validation, cols, size):
    if not len(cols):
        return np.zeros(size), 0., 0.

    def prepare(days):
        x = np.ascontiguousarray(np.stack([r.features[:, cols] for r in days]), dtype=np.float64)
        n = np.asarray([r.n_events for r in days], dtype=float)
        y = np.sum([r.target_sum[cols] for r in days], axis=0) / n.sum()
        return x, y, n / n.sum()

    x, y, n = prepare(train)
    a, b, m = prepare(validation)
    log_m = np.log(x.shape[1])

    def objective(weights, ridge):
        linear = x @ weights
        log_z = logsumexp(linear, axis=1)
        tilted = np.exp(linear - log_z[:, None]) * n[:, None]
        value = n @ (log_z - log_m) - y @ weights + ridge * (weights @ weights) / 2
        gradient = np.einsum("ij,ijk->k", tilted, x) - y + ridge * weights
        return value, gradient

    choices = []
    for ridge in RIDGES:
        fit = minimize(objective, np.zeros(len(cols)), args=(ridge,), jac=True, method="L-BFGS-B",
                       options={"maxiter": 120, "gtol": 1.e-7})
        if not fit.success or not np.isfinite(fit.fun):
            raise RuntimeError(f"Spatial optimization failed at ridge={ridge}: {fit.message}")
        value = m @ (logsumexp(a @ fit.x, axis=1) - log_m) - b @ fit.x
        choices.append((value, ridge, fit.x))
    val_loss, ridge, selected = min(choices, key=lambda a: (round(a[0], 10), -a[1]))
    weights = np.zeros(size)
    weights[cols] = selected
    return weights, float(val_loss), ridge


def candidate_columns(n_core):
    core = np.arange(n_core, dtype=int)
    extra = {name: n_core + i for i, name in enumerate(CHANNELS)}
    support = np.r_[core, [extra[name] for name in CONTROL_NAMES]]
    temperature = np.r_[core, extra["temperature"]]
    result = {"history": np.zeros(0, dtype=int), "existing": core, "support_only": support, "temperature": temperature}
    for name, predictors in LOCAL_ARMS.items():
        indices = [extra[column] for column in predictors]
        result[name] = np.r_[support, indices]
        result[f"{name}_direct"] = np.r_[core, indices]
    for name in ("global_Z_gate", "global_Qt_gate"):
        result[name] = np.r_[temperature, extra[name]]
    return result


def support_row(site, row, obs, features, n_core):
    scores = features[:, n_core + 1:n_core + 3]
    target_counts = scores[obs.targets].sum(axis=0, dtype=int)
    mass_share = obs.mass @ scores
    return {"site": site, "phase": row.split, "date": row.date, "events": row.n_cd,
            "z_target_support": target_counts[0], "qt_target_support": target_counts[1],
            "z_mass_support": mass_share[0], "qt_mass_support": mass_share[1]}


def slices(site_days):
    train = site_days[site_days.split.eq("train")].day.to_numpy()
    validation = site_days[site_days.split.eq("validation")].day.to_numpy()
    evaluation = site_days[site_days.split.eq("evaluation")].day.to_numpy()
    n = len(train)
    cuts = [int(f * n) for f in (0.45, 0.60, 0.80)]
    yield "rolling_1", train[:cuts[0]], train[cuts[0]:cuts[1]], train[cuts[1]:cuts[2]]
    yield "rolling_2", train[:cuts[1]], train[cuts[1]:cuts[2]], train[cuts[2]:]
    yield "final", train, validation, evaluation


def run_site(site):
    field = Fields(load_site(site, THRESHOLDS[site], zhaolou_local=True))
    local = LocalStatistics(field)
    cohort = field.site.days[field.site.days.n_cd.gt(0)]
    records, diagnostics = {}, []
    for row in cohort[cohort.split.ne("evaluation")].itertuples(index=False):
        obs, features, _, n_core = make_observation(field, local, row)
        records[row.day] = sample_day(row.day, obs.mass, features, obs.targets)
        diagnostics.append(support_row(site, row, obs, features, n_core))
    arms = candidate_columns(n_core)
    fits, selections = {}, []
    for fold, tr, va, te in slices(field.site.days):
        assert tr.max() < va.min() and va.max() < te.min()
        groups = [[records[t] for t in days if t in records] for days in (tr, va)]
        scored = set(te).intersection(cohort.day)
        totals = [sum(x.n_events for x in records_) for records_ in groups]
        common = {"site": site, "threshold_j": THRESHOLDS[site], "fold": fold,
                  "train_events": totals[0], "validation_events": totals[1], "test_positive_days": len(scored),
                  "train_start": pd.to_datetime(tr.min(), unit="D").date(), "train_end": pd.to_datetime(tr.max(), unit="D").date(),
                  "validation_end": pd.to_datetime(va.max(), unit="D").date(),
                  "test_start": pd.to_datetime(te.min(), unit="D").date(), "test_end": pd.to_datetime(te.max(), unit="D").date()}
        if min(totals) < 10 or len(scored) < 3:
            selections.append({**common, "status": "insufficient_events"})
            continue
        results = {name: fit_arm(*groups, cols, n_core + len(CHANNELS)) for name, cols in arms.items()}
        candidates = ("support_only", "Z", "Qt", "Z+Qt")
        picked = min(candidates, key=lambda a: (round(results[a][1], 9), len(arms[a]), a))
        direct = min(("existing", "Z_direct", "Qt_direct", "Z+Qt_direct"),
                     key=lambda a: (round(results[a][1], 9), len(arms[a]), a))
        fits[fold] = (scored, {name: details[0] for name, details in results.items()}, picked, direct)
        selections.extend({**common, "status": "scored", "arm": name, "ridge": result[2],
                           "validation_delta_vs_history": result[1], "selected_local_variant": name == picked,
                           "selected_direct_variant": name == direct}
                          for name, result in results.items())

    predictions = []
    for row in cohort[cohort.day.isin(set().union(*(fit[0] for fit in fits.values())))].itertuples(index=False):
        obs, design, mass, n_core = make_observation(field, local, row)
        if row.split == "evaluation":
            diagnostics.append(support_row(site, row, obs, design, n_core))
        for fold, (days, models, picked, direct) in fits.items():
            if row.day not in days:
                continue
            arm_order = list(models)
            linear = design @ np.stack([models[a] for a in arm_order], axis=1)
            loss, hit = (np.column_stack(item) for item in zip(
                *(score(mass + linear[:, i], obs.targets) for i in range(len(arm_order))), strict=True))
            daily = pd.DataFrame({"site": site, "threshold_j": THRESHOLDS[site], "fold": fold, "date": row.date,
                                  "event_on_day": np.arange(1, row.n_cd + 1), "voxel_id": obs.targets})
            for index, name in enumerate(arm_order):
                daily[f"nll_{name}"] = loss[:, index]
                daily[f"hit_{name}"] = hit[:, index].astype(np.int8)
            daily["nll_selected"] = daily[f"nll_{picked}"]
            daily["hit_selected"] = daily[f"hit_{picked}"]
            daily["nll_selected_direct"] = daily[f"nll_{direct}"]
            daily["hit_selected_direct"] = daily[f"hit_{direct}"]
            predictions.append(daily)

    events = pd.concat(predictions, ignore_index=True)
    assert len(events[events.fold.eq("final")]) == field.site.days.loc[field.site.days.split.eq("evaluation"), "n_cd"].sum()
    summary = summarize(site, events)
    destination = OUTPUT / site
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in (("metrics", summary), ("event_scores", events), ("support", pd.DataFrame(diagnostics)),
                        ("selection", pd.DataFrame(selections))):
        table.to_csv(destination / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(summary[summary.fold.eq("final")][["arm", "reference", "events", "gain", "gain_ci_low", "gain_ci_high"]].round(5).to_string(index=False), flush=True)


def summarize(site, events):
    comparisons = [("existing", "history"), ("support_only", "existing"), ("Z", "support_only"),
                   ("Qt", "support_only"), ("Z+Qt", "support_only"), ("Z+Qt", "Z"), ("Z+Qt", "Qt"),
                   ("Z_direct", "existing"), ("Qt_direct", "existing"), ("Z+Qt_direct", "existing"),
                   ("temperature", "existing"), ("global_Z_gate", "temperature"), ("global_Qt_gate", "temperature"),
                   ("selected", "support_only"), ("selected_direct", "existing")]
    rows = []
    for fold, data in events.groupby("fold", sort=False):
        days = as_days(data.date)
        for arm, reference in comparisons:
            difference = data[f"nll_{reference}"].to_numpy() - data[f"nll_{arm}"].to_numpy()
            hits = data[f"hit_{arm}"].to_numpy() - data[f"hit_{reference}"].to_numpy()
            low, high = intervals(np.column_stack([difference, hits]), days)
            rows.append({"site": site, "threshold_j": THRESHOLDS[site], "fold": fold, "arm": arm, "reference": reference,
                         "events": len(days), "positive_days": np.unique(days).size, "blocks_14d": np.unique((days-days.min())//14).size,
                         "gain": difference.mean(), "gain_ci_low": low[0], "gain_ci_high": high[0],
                         "base_1pct_hits": int(data[f"hit_{reference}"].sum()), "arm_1pct_hits": int(data[f"hit_{arm}"].sum()),
                         "hit_rate_ci_low": low[1], "hit_rate_ci_high": high[1]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    for item in parser.parse_args().only or THRESHOLDS:
        print(f"Processing {item}", flush=True)
        run_site(item)
