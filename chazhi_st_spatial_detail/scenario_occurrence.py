"""Compare Poisson and two-part occurrence probabilities using only donor records."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from engineering_scenarios import scenario_masks, scenario_table
from evaluate_engineering_scenarios import ROOT
from faces import load_all
from fixed_protocol import threshold_for
from scenario_rate import encoded, forecast_rates, observed_counts, poisson_nll, rate_options, scale_for, scenario_columns, train_rates


OCCURRENCE_ARMS = ("constant", "half_engineering", "engineering")
LOGISTIC_PENALTY = 0.15


def occurrence_options(training_x, y, query):
    loc, scale, columns = scale_for(training_x)
    matrix = np.column_stack((np.ones(len(y)), encoded(training_x, loc, scale, columns)))
    pooled = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    start = np.zeros(matrix.shape[1])
    start[0] = np.log(pooled / (1 - pooled))

    def loss(beta):
        logit = matrix @ beta
        coefficients = np.r_[0, beta[1:]]
        return ((np.logaddexp(0, logit) - y * logit).mean() + .5 * LOGISTIC_PENALTY * (coefficients @ coefficients),
                matrix.T @ (expit(logit) - y) / len(y) + LOGISTIC_PENALTY * coefficients)

    fit = minimize(loss, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-11})
    if not fit.success:
        raise RuntimeError(f"Occurrence fit failed: {fit.message}")
    value = expit(fit.x[0] + encoded(query, loc, scale, columns) @ fit.x[1:])
    return {"constant": np.full(len(query), pooled), "half_engineering": .5 * (value + pooled), "engineering": value}


def log_loss(p, y):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return -np.where(y, np.log(p), np.log1p(-p))


def hurdle_cell_probability(p_any, additional_mean, conditional_mass):
    return p_any * (1 - (1 - conditional_mass) * np.exp(-additional_mean * conditional_mass))


def fit_hurdle(target, donors, tables):
    values = [scenario_columns(tables[site.name])[site.eligible] for site in donors]
    counts = [observed_counts(site)[site.eligible] for site in donors]
    binary_loss, tail_loss = [], []
    for held in range(len(donors)):
        x = np.concatenate([a for index, a in enumerate(values) if index != held])
        y = np.concatenate([b for index, b in enumerate(counts) if index != held])
        matched = occurrence_options(x, y > 0, values[held])
        binary_loss.append({name: log_loss(p, counts[held] > 0).mean() for name, p in matched.items()})
        positive = counts[held] > 0
        tail = rate_options(train_rates(x[y > 0], y[y > 0] - 1), values[held][positive])
        tail_loss.append({name: poisson_nll(mu, counts[held][positive] - 1).mean() for name, mu in tail.items()})
    chosen_any = min(OCCURRENCE_ARMS, key=lambda name: np.mean([loss[name] for loss in binary_loss]))
    chosen_tail = min(OCCURRENCE_ARMS, key=lambda name: np.mean([loss[name] for loss in tail_loss]))
    x, y = np.concatenate(values), np.concatenate(counts)
    query = scenario_columns(tables[target.name])
    p_any = occurrence_options(x, y > 0, query)[chosen_any]
    additional_mean = rate_options(train_rates(x[y > 0], y[y > 0] - 1), query)[chosen_tail]
    np.testing.assert_allclose(hurdle_cell_probability(p_any, additional_mean, 1.), p_any)
    np.testing.assert_array_equal(hurdle_cell_probability(p_any, additional_mean, 0.), np.zeros(len(p_any)))
    return p_any, additional_mean, chosen_any, chosen_tail


def run():
    sites = load_all()
    tables = {name: scenario_table(site) for name, site in sites.items()}
    summaries, daily = [], []
    for name, site in sites.items():
        donors = [other for key, other in sites.items() if key != name]
        days = np.flatnonzero(site.eligible)
        truth = observed_counts(site)[days]
        positive = truth > 0
        mu = forecast_rates(site, donors, tables).expected[days]
        p, nu, chosen_any, chosen_tail = fit_hurdle(site, donors, tables)
        p, nu = p[days], nu[days]
        hurdle_nll = log_loss(p, positive) + np.where(positive, poisson_nll(nu, (truth - 1).clip(min=0)), 0)
        alternatives = {"poisson": (-np.expm1(-mu), mu, poisson_nll(mu, truth)),
                        "hurdle": (p, p * (1 + nu), hurdle_nll)}
        for method, (probability, expectation, count_loss) in alternatives.items():
            rows = pd.DataFrame({"site": name, "threshold_j": threshold_for(site), "method": method, "date": site.dates[days],
                                 "observed_count": truth, "expected_count": expectation, "prob_any": probability,
                                 "positive_extra_expected_count": nu if method == "hurdle" else np.nan,
                                 "any_log_loss": log_loss(probability, positive), "brier": (probability - positive) ** 2,
                                 "count_nll": count_loss})
            daily.append(rows)
            for (family, state), mask in scenario_masks(tables[name]).items():
                selected = mask[days]
                if not selected.any():
                    continue
                r = rows.loc[selected]
                summaries.append({"site": name, "threshold_j": threshold_for(site), "method": method, "family": family,
                                  "state": state, "days": int(selected.sum()), "observed_events": int(r.observed_count.sum()),
                                  "expected_events": r.expected_count.sum(), "observed_any_rate": positive[selected].mean(),
                                  "mean_forecast_prob_any": r.prob_any.mean(), "any_log_loss": r.any_log_loss.mean(),
                                  "brier": r.brier.mean(), "count_nll": r.count_nll.mean(),
                                  "hurdle_source_occurrence_choice": chosen_any, "hurdle_source_positive_count_choice": chosen_tail})
        print(f"{name}: held-out {len(days)} days, hurdle parts {chosen_any}/{chosen_tail}", flush=True)
    output = ROOT / "occurrence"
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(daily, ignore_index=True).to_csv(output / "daily.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "scenario_comparison.csv", index=False)
    (output / "scope.txt").write_text(
        "Poisson and hurdle forecasts use source-only fits and the same target eligible issues.\n"
        "Under the hurdle, P(N>=1)=pi and N|N>=1=1+Poisson(nu). For a region with conditional location mass p,\n"
        "P(N_region>=1)=pi*[1-(1-p)*exp(-nu*p)] assuming conditional independent locations.\n"
        "Prediction scores condition on the archived evaluable catalogue window. Site monitoring exposure has heterogeneous verification.\n",
        encoding="utf8")


if __name__ == "__main__":
    run()
