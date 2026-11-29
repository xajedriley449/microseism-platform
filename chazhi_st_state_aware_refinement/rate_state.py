"""Replay occurrence rates with explicit engineering state and a nonzero background."""

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, xlogy


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
PRIOR = WORKSPACE / "chazhi_st_multiworkface_relative"


def previous_module(filename):
    """Use the existing transfer pipeline without shadowing another module."""
    spec = spec_from_file_location(f"_state_aware_prior_{filename}", PRIOR / f"{filename}.py")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prior_data = previous_module("data")
catalog = prior_data.catalog
load_site = prior_data.load_site
EngineeringCount = previous_module("model").EngineeringCount


OUTPUT = HERE / "rate"
THRESHOLD = 10000.0
CUTOFF = "2021-12-31"
TAIL_HALF_LIFE = 3.0
LAGS = np.arange(2, 30)
ARCHIVE_DAYS = WORKSPACE / "chazhi_st_release_benchmark/cohorts/days.csv"
STRESS = WORKSPACE / "chazhi_st_cross_workface/zero_activity_stress_v3/results/daily_inputs.csv"
BASELINE = PRIOR / "results/source_model.json"


@dataclass(frozen=True)
class Inputs:
    site: object
    n_cd: np.ndarray
    n_ab: np.ndarray
    advance_today: np.ndarray
    features: np.ndarray
    usable: np.ndarray
    stop_run: np.ndarray
    declared_stop_today: np.ndarray
    direct_zero_today: np.ndarray


def site_inputs(name):
    site = load_site(name)
    project = WORKSPACE / f"chazhi_{name}_new6"
    path = project / ("data/reference/production_daily.csv" if name == "6306" else "data/source/daily_catalog.csv")
    rows = catalog.read_csv(path)
    advance = catalog.advance_values(rows, name)
    dates = [date.fromisoformat(day) for day in site.dates]
    history = np.asarray([[advance.get(day - timedelta(days=int(lag)), np.nan) for lag in LAGS] for day in dates])
    np.testing.assert_allclose(history[:, 0], site.advance[:, 0], equal_nan=True, atol=1e-10, rtol=0)
    np.testing.assert_allclose(history[:, :7].sum(axis=1), site.advance[:, 2], equal_nan=True, atol=1e-10, rtol=0)
    today = np.asarray([advance.get(day, np.nan) for day in dates])
    known_history = np.isfinite(history[:, :7]).all(axis=1)
    fill = np.nan_to_num(history[:, :7], nan=0).mean(axis=1)
    transformed = np.log1p(np.minimum(np.where(np.isfinite(history), history, fill[:, None]), 12.0)) / np.log(4.0)
    weights = 2.0 ** (-np.arange(len(LAGS) - 1) / TAIL_HALF_LIFE)
    tail = transformed[:, 1:] @ (weights / weights.sum())
    features = np.column_stack((np.ones(len(dates)), transformed[:, 0], tail))
    consecutive_zero_reports = np.cumprod(history == 0, axis=1).sum(axis=1)
    rate_labels = site.event_energy >= THRESHOLD
    n_cd = np.bincount(site.event_day[rate_labels], minlength=len(dates))
    n_ab = np.bincount(site.event_day[~rate_labels], minlength=len(dates))
    if name == "6306":
        declared = {row["source_day"] for row in rows if row["opinion_valid"] == "1" and row["production_opinion"] == "停止生产"}
        explicit_zero = set()
    else:
        declared = set()
        explicit_zero = {row["date"] for row in rows if row["direct_report_daily_advance_m"]
                         and float(row["direct_report_daily_advance_m"]) == 0}
    return Inputs(site, n_cd, n_ab, today, features, known_history, consecutive_zero_reports,
                  np.isin(site.dates, list(declared)) & (today == 0), np.isin(site.dates, list(explicit_zero)))


@dataclass(frozen=True)
class StateRate:
    background: float
    current: float
    recent_tail: float
    baseline_when_reports_missing: float

    @classmethod
    def fit(cls, inputs, mask):
        train = inputs.features[mask & inputs.usable]
        counts = inputs.n_cd[mask & inputs.usable]
        if len(train) < 2 or not counts.any():
            raise ValueError("Too little source-only rate training data")

        def loss(params):
            rate = train @ params
            # The small positive background is estimable even on train sets with no
            # prolonged-stoppage positives. All component rates remain nonnegative.
            prior = 5.0 * params[0] - 0.5 * np.log(params[0]) + 0.1 * (params[1:] @ params[1:])
            jac = train.T @ (1 - counts / rate)
            jac[0] += 5.0 - 0.5 / params[0]
            jac[1:] += 0.2 * params[1:]
            return (rate - counts * np.log(rate)).sum() + prior, jac

        fit = minimize(loss, [0.08, 0.55, 0.3], method="L-BFGS-B", jac=True,
                       bounds=[(1e-6, None), (0, None), (0, None)], options={"ftol": 1e-13})
        if not fit.success:
            raise RuntimeError(f"Additive state model did not converge: {fit.message}")
        return cls(*fit.x, float(inputs.n_cd[mask].mean()))

    def forecast(self, inputs):
        parts = inputs.features * [self.background, self.current, self.recent_tail]
        rates = np.where(inputs.usable, parts.sum(axis=1), self.baseline_when_reports_missing)
        return rates, np.where(inputs.usable[:, None], parts, np.nan)


def get_scopes(inputs, stress_days, double_days):
    site = inputs.site
    evaluation = site.strict & (site.split == "evaluation")
    zero_lag, zero_week = site.advance[:, 0] == 0, site.advance[:, 2] == 0
    same_zero = inputs.advance_today == 0
    if site.name == "6306":
        scopes = {"strict_eval": evaluation, "strict_eval_lag0m": evaluation & zero_lag,
                  "strict_eval_lag7x0m": evaluation & zero_week,
                  "strict_eval_today0m_hindsight": evaluation & same_zero,
                  "strict_eval_declared_stop_hindsight": evaluation & inputs.declared_stop_today}
    else:
        scopes = {"all_reconciled": site.eligible, "all_reconciled_lag0m": site.eligible & zero_lag,
                  "all_reconciled_lag7x0m": site.eligible & zero_week,
                  "all_reconciled_today0m_hindsight": site.eligible & same_zero,
                  "strict_eval": evaluation, "strict_eval_active_lag": evaluation & (site.advance[:, 0] > 0),
                  "strict_eval_today0m_hindsight": evaluation & same_zero,
                  "zero_reconciled_57": np.isin(site.dates, stress_days),
                  "zero_double_reconciled_56": np.isin(site.dates, double_days)}
        assert np.all(inputs.n_cd[scopes["zero_reconciled_57"]] == 0)
        assert np.all(inputs.direct_zero_today[scopes["zero_reconciled_57"]])
        assert inputs.n_ab[scopes["zero_reconciled_57"]].sum() == 56
        assert inputs.n_ab[scopes["zero_double_reconciled_56"]].sum() == 55
    return scopes


def all_forecasts(inputs, frozen, source, local):
    site = inputs.site
    prior = frozen.forecast(site.advance)
    rate, parts = source.forecast(inputs)
    forecasts = {"frozen_engineering": prior, "additive_6306": rate,
                 "hard_zero_lag0m": np.where(site.advance[:, 0] == 0, 0, prior),
                 "hard_zero_lag7x0m": np.where(site.advance[:, 2] == 0, 0, prior),
                 "hard_zero_today_hindsight": np.where(inputs.advance_today == 0, 0, prior)}
    if local is not None:
        local_rate = local.forecast(inputs)[0]
        forecasts["additive_1208_local"] = local_rate
        # Preserve the frozen source active regime. Mix in the independently
        # fitted local idle rate only as consecutive known zero reports accumulate.
        idle_weight = 1 - 2 ** (-np.maximum(inputs.stop_run / TAIL_HALF_LIFE - 1, 0))
        forecasts["source_active_local_idle_1208"] = (1 - idle_weight) * rate + idle_weight * local_rate
    return forecasts, parts


def score(forecasts, counts, mask):
    truth = counts[mask]
    for name, rate in forecasts.items():
        forecast = rate[mask]
        probability = -np.expm1(-forecast)
        loss = forecast - xlogy(truth, forecast) + gammaln(truth + 1)
        yield {"model": name, "days": len(truth), "observed_cd": int(truth.sum()),
               "observed_positive_days": int(np.count_nonzero(truth)),
               "predicted_expected_cd": forecast.sum(), "any_event_p_mean": probability.mean(),
               "poisson_nll": loss.mean(), "any_event_brier": np.mean((probability - (truth > 0)) ** 2),
               "hard_missed_positive_days": int(np.count_nonzero((forecast == 0) & (truth > 0)))}


def main():
    source, target = site_inputs("6306"), site_inputs("1208")
    packet = json.loads(BASELINE.read_text(encoding="utf-8"))
    frozen = EngineeringCount(**packet["count_engineering"])
    train_source = source.site.strict & (source.site.dates <= CUTOFF)
    train_local = target.site.eligible & (target.site.dates <= "2023-02-28")
    soft = StateRate.fit(source, train_source)
    local_soft = StateRate.fit(target, train_local)
    assert int(train_source.sum()) == packet["training_days"] == 433
    assert int(source.n_cd[train_source].sum()) == packet["training_cd_records"] == 415
    official = pd.read_csv(ARCHIVE_DAYS, dtype={"site": str, "date": str})
    stress = official.loc[(official.site == "1208") & (official.zero_stress == 1)]
    double = stress.loc[stress.zero_stress_double_reconciled == 1]
    stress_details = pd.read_csv(STRESS, dtype={"date": str}).query("scope == 'zero_stress'")
    assert len(stress) == 57 and len(double) == 56 and len(stress_details) == 57
    assert stress.date.tolist() == stress_details.date.tolist()
    assert stress_details.daily_advance_direct_m.eq(0).all() and stress_details.sos_cd_count.eq(0).all()
    summaries = []
    details = []
    for inputs, local_model in ((source, None), (target, local_soft)):
        site = inputs.site
        forecasts, parts = all_forecasts(inputs, frozen, soft, local_model)
        reports = {"site": site.name, "date": site.dates, "split": site.split, "n_cd": inputs.n_cd, "n_ab": inputs.n_ab,
                   "strict": site.strict, "eligible": site.eligible, "advance_d0_scoring_only": inputs.advance_today,
                   "declared_stop_and_zero_d0_scoring_only": inputs.declared_stop_today,
                   "advance_d2_m": site.advance[:, 0], "advance_7d_m_through_d2": site.advance[:, 2],
                   "consecutive_zero_through_d2": inputs.stop_run, "engineering_complete": inputs.usable,
                   "soft_background": parts[:, 0], "soft_push": parts[:, 1], "soft_tail": parts[:, 2], **forecasts}
        details.append(pd.DataFrame(reports))
        for scope, mask in get_scopes(inputs, stress.date, double.date).items():
            for row in score(forecasts, inputs.n_cd, mask):
                summaries.append({"site": site.name, "scope": scope, **row})
    contradiction = source.declared_stop_today & source.site.strict & (source.site.split == "evaluation") & (source.n_cd > 0)
    source_site = source.site
    contradiction_event = contradiction[source_site.event_day] & (source_site.event_energy >= THRESHOLD)
    examples = pd.DataFrame({"date": source_site.dates[source_site.event_day[contradiction_event]],
                             "event_id": source_site.event_id[contradiction_event],
                             "energy_j": source_site.event_energy[contradiction_event],
                             "explicit_blast_annotation": source_site.event_explicit_blast[contradiction_event]})
    total = pd.DataFrame(summaries)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.concat(details, ignore_index=True).to_csv(OUTPUT / "daily_rates.csv", index=False)
    examples.to_csv(OUTPUT / "observed_cd_on_declared_stop.csv", index=False)
    protocol = {
        "threshold_j": THRESHOLD, "known_inputs": "Engineering reports D-2 through D-29 under assumed D-2 availability. No real target seismic history.",
        "lag_policy": "The most recent 7 reports D-2 through D-8 must be known. Older missing values are filled with this known window's average; use the training mean on insufficient recent reporting.",
        "model": "Poisson rate = nonzero background + scaled log current advance + exponentially weighted prior advance tail. Positive background prior retains some probability in the absence of observed train stoppage activity. No measured neighbor features provided.",
        "source_cutoff_inclusive": CUTOFF, "engineering_tail_half_life_days": TAIL_HALF_LIFE,
        "state_fit_6306": asdict(soft), "state_fit_1208_local_sensitivity_not_transfer": asdict(local_soft),
        "source_train_days": int(train_source.sum()), "source_train_known_engineering_days": int((train_source & source.usable).sum()),
        "local_train_days": int(train_local.sum()), "local_train_known_engineering_days": int((train_local & target.usable).sum()),
        "local_fit_cutoff_inclusive": "2023-02-28", "comparison_inputs": str(BASELINE.relative_to(WORKSPACE).as_posix()),
        "stop_proxy_precision": "Zero D-2 advance (lag0m) or seven known zero days (lag7x0m) is not proof of today's stoppage. Same-day actual advance and ledger status are scoring diagnostics / hindsight only, never soft model input.",
        "local_1208_scope": "The local 1208 and hybrid arms contribute to heldout and stress comparisons only; all_reconciled overlaps their local train interval.",
        "hybrid_1208": "Use the source-only additive rate until three consecutive known zero advance reports; every subsequent three zero reports halve its mixture weight in favor of the early-1208 fit. State transition and tail half-life fixed before evaluating the hybrid outcomes.",
        "zero_window": {"57_days_cd": 0, "57_days_ab": 56, "56_days_ab": 55, "date_start": "2023-08-01", "date_end": "2023-09-26"},
    }
    # Keep local fits distinct from true cross-face test rows.
    overlap = total.model.isin(["additive_1208_local", "source_active_local_idle_1208"]) & total.scope.str.startswith("all_reconciled")
    total.loc[~overlap].to_csv(OUTPUT / "summary.csv", index=False)
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    main_scopes = ["strict_eval", "zero_reconciled_57", "strict_eval_declared_stop_hindsight", "strict_eval_today0m_hindsight"]
    print(total.loc[total.scope.isin(main_scopes), ["site", "scope", "model", "days", "observed_cd",
                                                     "predicted_expected_cd", "poisson_nll", "hard_missed_positive_days"]].to_string(index=False))


if __name__ == "__main__":
    main()
