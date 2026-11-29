"""Fit a marked temporal ETAS model and replay legal next-day count forecasts."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.sparse import csr_matrix
from scipy.special import gammaln


OUTPUT = Path(__file__).resolve().parent
ROUTE = OUTPUT.parents[1] / "chazhi_st_event_process"
V5 = ROUTE / "results/v5_end_to_end"
sys.path.insert(0, str(ROUTE))
sys.path.insert(0, str(V5))
from catalog import C_D_MIN_J, MINING_COLUMNS, load_site
from temporal import MINING_RIDGE, _mining_design
from windows import load_windows


LOOKBACK = 9.0
ENERGY_THRESHOLDS = (1000.0, 3000.0, C_D_MIN_J)
KERNEL_SHAPES = ((0.02, 1.1), (0.02, 1.5), (0.15, 1.1), (0.15, 1.5))
BACKGROUNDS = ("constant", "advance")
FUTURE_BINS = 288
LOG_ENERGY_CAP = float(np.log(100.0))
FIT_SUPPORT = {"6306": ((433, 415), (119, 33)), "1208": ((241, 83), (31, 56))}


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class Omori:
    c_days: float
    power: float

    @property
    def normalizer(self):
        power = 1 - self.power
        return ((self.c_days + LOOKBACK) ** power - self.c_days ** power) / power

    def density(self, lag):
        return (lag + self.c_days) ** -self.power / self.normalizer

    def cdf(self, lag):
        lag = np.clip(lag, 0.0, LOOKBACK)
        power = 1 - self.power
        return np.expm1(power * np.log1p(lag / self.c_days)) * self.c_days ** power / (power * self.normalizer)

    def cdf_integral(self, lag):
        clipped = np.clip(lag, 0.0, LOOKBACK)
        c = self.c_days
        power = 1 - self.power
        outer = c ** (power + 1) * np.expm1((power + 1) * np.log1p(clipped / c)) / (power + 1)
        return (outer - c ** power * clipped) / (power * self.normalizer) + np.maximum(lag - LOOKBACK, 0.0)


def day_counts(site):
    times = site.times[site.energy_j >= C_D_MIN_J]
    return np.bincount(times.astype(int), minlength=len(site.dates))


def catalogue(site, cutoff, length):
    keep = (site.energy_j >= cutoff) & (site.times < length)
    return site.times[keep], np.clip(np.log(site.energy_j[keep] / cutoff), 0.0, LOG_ENERGY_CAP)


def parent_design(times, train, kernel):
    """Exact conditional-intensity rows and integrated exposure for observed days."""
    calendar_day = times.astype(int)
    receivers = times[train[calendar_day]]
    first = np.searchsorted(times, receivers - LOOKBACK, side="right")
    last = np.searchsorted(times, receivers, side="left")
    width = last - first
    indptr = np.r_[0, np.cumsum(width)]
    parent = np.repeat(first - indptr[:-1], width) + np.arange(indptr[-1])
    dt = np.repeat(receivers, width) - times[parent]
    if np.any(dt <= 0) or np.any(dt >= LOOKBACK):
        raise AssertionError("Noncausal or out-of-history event pair")
    density = csr_matrix((kernel.density(dt), parent, indptr), shape=(len(receivers), len(times)))

    receiver_days = calendar_day[:, None] + np.arange(int(LOOKBACK) + 1)[None, :]
    exposed = (receiver_days < len(train)) & train[np.minimum(receiver_days, len(train) - 1)]
    offset = receiver_days - times[:, None]
    exposure = np.sum((kernel.cdf(offset + 1) - kernel.cdf(offset)) * exposed, axis=1)
    return density, exposure, receivers.astype(int)


def objective_factory(train_design, event_design, density=None, exposure=None, logenergy=None, train_marks=None):
    dim = train_design.shape[1]

    def objective(parameters):
        coef = parameters[:dim]
        at_day = np.exp(train_design @ coef)
        event_bkg = np.exp(event_design @ coef)
        ridge = 0.5 * MINING_RIDGE * (coef[1:] @ coef[1:])
        grad_background = train_design.T @ at_day
        grad_background[1:] += MINING_RIDGE * coef[1:]
        if density is None:
            value = at_day.sum() - np.log(event_bkg).sum() + ridge
            return value, grad_background - event_design.sum(axis=0)

        branching, alpha = parameters[dim:]
        norm = np.exp(alpha * train_marks).mean()
        energy_weights = np.exp(alpha * logenergy) / norm
        intensity_from_parents = density @ energy_weights
        rate = event_bkg + branching * intensity_from_parents
        prior_integrated = exposure @ energy_weights
        value = at_day.sum() + branching * prior_integrated - np.log(rate).sum() + ridge
        grad_background -= event_design.T @ (event_bkg / rate)
        grad_branching = prior_integrated - np.sum(intensity_from_parents / rate)
        average_mark = np.average(train_marks, weights=np.exp(alpha * train_marks))
        dweight = energy_weights * (logenergy - average_mark)
        grad_alpha = branching * (exposure @ dweight - ((density @ dweight) / rate).sum())
        return value, np.r_[grad_background, grad_branching, grad_alpha]

    return objective


def fit_model(design, train, times, marks, kernel):
    event_days = times.astype(int)
    train_marks = marks[train[event_days]]
    train_events = event_days[train[event_days]]
    dim = design.shape[1]
    initial = np.r_[np.log(len(train_events) / train.sum()), np.zeros(dim - 1)]
    bounds = [(-12.0, 10.0)] + [(-2.0, 2.0)] * (dim - 1)
    if kernel is None:
        objective = objective_factory(design[train], design[train_events])
        starts = (initial,)
    else:
        density, exposure, receivers = parent_design(times, train, kernel)
        np.testing.assert_array_equal(receivers, train_events)
        objective = objective_factory(design[train], design[train_events], density, exposure, marks, train_marks)
        initial[0] += np.log(0.6)
        starts = (np.r_[initial, 0.35, 0.20], np.r_[initial, 0.70, 0.55])
        bounds += [(0.0, 0.95), (0.0, 1.0)]
        # Check the analytic marked likelihood gradient away from parameter bounds.
        probe = starts[0]
        shifts = np.eye(len(probe)) * 1e-5
        numeric = np.array([(objective(probe + delta)[0] - objective(probe - delta)[0]) / 2e-5 for delta in shifts])
        np.testing.assert_allclose(numeric, objective(probe)[1], rtol=2e-5, atol=1e-4)
    fits = [minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds,
                     options={"maxiter": 350, "ftol": 1e-11, "gtol": 1e-6}) for start in starts]
    valid = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
    if not valid:
        raise RuntimeError(f"Convergence failed for {kernel}: {[fit.message for fit in fits]}")
    result = min(valid, key=lambda item: item.fun)
    branching, alpha = (result.x[-2:].tolist() if kernel else (0.0, 0.0))
    return dict(background_coefficients=result.x[:dim].tolist(), branching=float(branching), alpha=float(alpha),
                energy_weight_normalizer=float(np.exp(alpha * train_marks).mean()),
                training_event_count=int(len(train_events)), training_objective=float(result.fun),
                optimizer_iterations=int(result.nit), optimizer_successful_starts=len(valid))


def forecast(design, times, marks, days, setting, bins=FUTURE_BINS):
    """Conditional expected window counts, including offspring born in the window."""
    base = np.exp(design[days] @ np.asarray(setting["background_coefficients"]))
    branching = setting["branching"]
    if not branching:
        return base * setting["train_cd_fraction"]
    kernel = Omori(**setting["kernel"])
    energy_weights = np.exp(setting["alpha"] * marks) / setting["energy_weight_normalizer"]
    # Assume within-bin offspring intensity is locally constant to discretize the renewal equation.
    # Integrate the contribution of the observed parents over each bin without that approximation.
    h = 1.0 / bins
    steps = np.linspace(0.0, 1.0, bins + 1)
    antiderivative = kernel.cdf_integral(steps)
    descendants = np.r_[antiderivative[1] / h, np.diff(antiderivative, n=2) / h]
    denominator = np.r_[1.0, np.zeros(bins - 1)] - branching * descendants
    initial = np.repeat((base * h)[:, None], bins, axis=1)
    left = np.searchsorted(times, days - LOOKBACK, side="right")
    right = np.searchsorted(times, days, side="left")
    for i, (day, j, k) in enumerate(zip(days, left, right, strict=True)):
        if j < k:
            offsets = (day - times[j:k])[:, None] + steps[None, :]
            initial[i] += branching * np.sum(np.diff(kernel.cdf(offsets), axis=1) * energy_weights[j:k, None], axis=0)
    expected_binned_total = lfilter([1.0], denominator, initial, axis=1)
    mean = expected_binned_total.sum(axis=1) * setting["train_cd_fraction"]
    if not np.all(np.isfinite(mean) & (mean > 0)):
        raise ValueError("Nonpositive or nonfinite conditional expectation")
    return mean


def nll(mean, actual):
    return float(np.mean(mean - actual * np.log(mean) + gammaln(actual + 1)))


def rate_setting(design, train, times, marks, cutoff, background, kernel, train_cd):
    setting = fit_model(design, train, times, marks, kernel)
    return dict(energy_min_j=cutoff, bg=background, kernel=asdict(kernel) if kernel else None,
                train_cd_fraction=float(train_cd / setting["training_event_count"]), **setting)


def fit_site(site):
    end = int(np.flatnonzero(site.split == "validation")[-1]) + 1
    split = site.split[:end]
    eligible = (site.strict if site.name == "6306" else site.primary)[:end]
    train = (split == "train") & eligible
    validation = (split == "validation") & eligible
    counts = day_counts(site)[:end]
    train_cd = int(counts[train].sum())
    support = ((int(train.sum()), train_cd), (int(validation.sum()), int(counts[validation].sum())))
    if support != FIT_SUPPORT[site.name]:
        raise ValueError(f"Unexpected training/validation support: {support}")
    advance, scalers = _mining_design(site.mining[:end], train)
    designs = {"constant": advance[:, :1], "advance": advance}
    validation_days = np.flatnonzero(validation)
    validation_counts = counts[validation_days]

    pool = {"etas": [], "poisson": []}
    rows = []
    for cutoff in ENERGY_THRESHOLDS:
        times, marks = catalogue(site, cutoff, end)
        for bg in BACKGROUNDS:
            design = designs[bg]
            for kernel_shape in (None,) + KERNEL_SHAPES:
                kernel = Omori(*kernel_shape) if kernel_shape else None
                family = "etas" if kernel else "poisson"
                model = rate_setting(design, train, times, marks, cutoff, bg, kernel, train_cd)
                val_mean = forecast(design, times, marks, validation_days, model)
                scale = float(validation_counts.sum() / val_mean.sum())
                model.update(scale=scale, validation_raw_nll=nll(val_mean, validation_counts),
                             validation_scaled_nll=nll(scale * val_mean, validation_counts))
                pool[family].append(model)
                rows.append(dict(site=site.name, family=family, energy_min_j=cutoff, bg=bg,
                                 c_days=kernel.c_days if kernel else "", power=kernel.power if kernel else "",
                                 branching=model["branching"], alpha=model["alpha"], scale=scale,
                                 validation_raw_nll=model["validation_raw_nll"],
                                 validation_scaled_nll=model["validation_scaled_nll"],
                                 training_objective=model["training_objective"]))
    choose = lambda models: min(models, key=lambda model: model["validation_scaled_nll"])
    chosen = choose(pool["etas"])
    matched = next(model for model in pool["poisson"]
                   if (model["energy_min_j"], model["bg"]) == (chosen["energy_min_j"], chosen["bg"]))
    by_cutoff = {f"etas_min{int(cutoff)}": choose([model for model in pool["etas"] if model["energy_min_j"] == cutoff])
                 for cutoff in ENERGY_THRESHOLDS}
    models = {"etas_selected": chosen, "poisson_matched": matched, "poisson_selected": choose(pool["poisson"]), **by_cutoff}
    state = dict(site=site.name, support=support, source_hashes=site.source_hashes, code_sha256=hash_file(Path(__file__)),
                 fit_through=site.dates[end - 1].isoformat(), mining_columns=list(MINING_COLUMNS), advance_scalers=scalers,
                 training_dates=[site.dates[i].isoformat() for i in np.flatnonzero(train)],
                 validation_dates=[site.dates[i].isoformat() for i in validation_days],
                 lookback_days=int(LOOKBACK), count_threshold_j=C_D_MIN_J, models=models)
    write_json(OUTPUT / f"{site.name}_fit_state.json", state)
    write_csv(OUTPUT / f"{site.name}_validation_grid.csv", rows)
    print(f"{site.name} ETAS: {chosen['energy_min_j']:.0f} J, {chosen['bg']}, branching {chosen['branching']:.4f}, "
          f"alpha {chosen['alpha']:.4f}, validation working score {chosen['validation_scaled_nll']:.6f}", flush=True)


def restore_design(mining, scalers):
    columns = [np.ones(len(mining))]
    for spec in scalers:
        feature = mining[:, spec["column"]]
        known = np.isfinite(feature)
        if spec["train_sd"] > 1e-10:
            normalized = np.where(known, (feature - spec["train_median"]) / spec["train_sd"], 0.0)
            columns.append(np.clip(normalized, -8.0, 8.0))
        if spec["missing_indicator"]:
            columns.append((~known).astype(float))
    return np.column_stack(columns)


def predict_site(site):
    path = OUTPUT / f"{site.name}_fit_state.json"
    lock = read_json(OUTPUT / "fit_lock.json")
    if lock[site.name] != hash_file(path):
        raise ValueError("The fitted state changed after freezing")
    state = read_json(path)
    if state["code_sha256"] != hash_file(Path(__file__)) or state["source_hashes"] != site.source_hashes:
        raise ValueError("The ETAS source or frozen catalogue changed after fitting")
    advance = restore_design(site.mining, state["advance_scalers"])
    designs = {"constant": advance[:, :1], "advance": advance}
    windows, _, audit = load_windows(site)
    full_dates = [day.isoformat() for day in site.dates]
    date_index = {day: i for i, day in enumerate(full_dates)}
    indices = np.array(sorted({date_index[day] for truth in windows.values() for day in truth}))
    dates = [full_dates[i] for i in indices]
    if min(dates) <= state["fit_through"]:
        raise ValueError("Forecast dates overlap model selection")
    output = []
    summary = []
    numerical_check = {}
    for method, setting in state["models"].items():
        design = designs[setting["bg"]]
        times, marks = catalogue(site, setting["energy_min_j"], len(site.dates))
        mean = forecast(design, times, marks, indices, setting)
        if setting["branching"]:
            sample = np.argsort(mean)[np.linspace(0, len(mean) - 1, 12, dtype=int)]
            finer = forecast(design, times, marks, indices[sample], setting, bins=2 * FUTURE_BINS)
            np.testing.assert_allclose(mean[sample], finer, rtol=0.003, atol=1e-6)
            numerical_check[method] = float(np.max(np.abs(mean[sample] / finer - 1)))
            # A synthetic event at D and changes after D must leave the forecast at D identical.
            d = int(indices[sample[-1]])
            truncated = np.searchsorted(times, d, side="left")
            edited_times = np.r_[times[:truncated], d, d + 0.01]
            edited_marks = np.r_[marks[:truncated], LOG_ENERGY_CAP, LOG_ENERGY_CAP]
            np.testing.assert_allclose(forecast(design, edited_times, edited_marks, np.array([d]), setting),
                                       mean[sample[-1]:sample[-1]+1], rtol=1e-12, atol=1e-14)
        by_date = dict(zip(dates, mean, strict=True))
        for window, truth in windows.items():
            keys = sorted(truth)
            raw = np.array([by_date[key] for key in keys])
            calibrated = raw * setting["scale"]
            actual = np.array([truth[key] for key in keys])
            for date, cd, val, unscaled in zip(keys, actual, calibrated, raw, strict=True):
                output.append(dict(site=site.name, date=date, window=window, method=method,
                                   n_cd=int(cd), mu=float(val), mu_raw=float(unscaled)))
            summary.append(dict(site=site.name, window=window, method=method, days=len(keys), observed=int(actual.sum()),
                                expected=float(calibrated.sum()), count_nll=nll(calibrated, actual),
                                raw_count_nll=nll(raw, actual), mae=float(np.mean(np.abs(calibrated-actual)))))
    write_json(OUTPUT / f"{site.name}_audit.json", {**audit, "fit_hash": lock[site.name],
                 "renewal_max_relative_change_288_to_576_bins": numerical_check,
                 "synthetic_at_issue_and_after_falsification_passed": True})
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "predict"))
    args = parser.parse_args()
    if args.stage == "fit":
        for name in FIT_SUPPORT:
            fit_site(load_site(name))
        write_json(OUTPUT / "fit_lock.json", {name: hash_file(OUTPUT / f"{name}_fit_state.json") for name in FIT_SUPPORT})
    else:
        results, summary = [], []
        for name in FIT_SUPPORT:
            records, stats = predict_site(load_site(name))
            results.extend(records)
            summary.extend(stats)
        write_csv(OUTPUT / "daily_forecasts.csv", results)
        write_csv(OUTPUT / "forecast_summary.csv", summary)


if __name__ == "__main__":
    main()
