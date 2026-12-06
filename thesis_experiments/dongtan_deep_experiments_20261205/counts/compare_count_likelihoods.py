"""Calibrate complete next-day count distributions on 2022 only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, gammaln, logit


PROJECT = Path(__file__).resolve().parents[2] / "chazhi_6306_new6"


def poisson(mu, count):
    return mu - count * np.log(mu) + gammaln(count + 1)


def probability(mu):
    return -np.expm1(-mu)


def negbin(mu, count, dispersion):
    if dispersion <= 1e-8:
        return poisson(mu, count), probability(mu)
    size = 1 / dispersion
    zero_log_p = -size * np.log1p(mu / size)
    log_p = (gammaln(count + size) - gammaln(size) - gammaln(count + 1)
             + zero_log_p + count * (np.log(mu) - np.log(size + mu)))
    return -log_p, -np.expm1(zero_log_p)


def hurdle(mu, count, x, beta):
    occurrence = np.clip(expit(x @ beta[:-1]), 1e-9, 1 - 1e-9)
    rate = mu * np.exp(beta[-1])
    positive = count > 0
    nll = np.where(positive, -np.log(occurrence) + poisson(rate, count) + np.log(probability(rate)),
                   -np.log1p(-occurrence))
    return nll, occurrence, occurrence * rate / probability(rate)


def _bootstrap(part, candidate, reference):
    grouped = part.assign(delta=part[candidate] - part[reference]).groupby(part["day"].dt.to_period("M"))["delta"].agg(["sum", "size"])
    sums, sizes = grouped["sum"].to_numpy(), grouped["size"].to_numpy()
    draws = np.random.default_rng(8742).integers(len(grouped), size=(3000, len(grouped)))
    return np.quantile(sums[draws].sum(1) / sizes[draws].sum(1), [0.025, 0.975])


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    main = pd.read_csv(PROJECT / "results/dongtan_engineering_prior_v3/temporal_forecasts.csv", parse_dates=["day", "asof_day"])
    ext = pd.read_csv(PROJECT / "results/6306_frozen_temporal_extension_v1/daily_forecasts.csv", parse_dates=["day", "asof_day"])
    observed = pd.concat([main.loc[main["model"].eq("recent_rate")].rename(columns={"n_obs":"count"}),
                          ext.loc[ext["model"].eq("cd_recent_rate")].rename(columns={"observed":"count"}).assign(split="extension")])
    data = observed.loc[observed["threshold_j"].eq(10_000), ["day", "asof_day", "split", "count", "mu"]].sort_values("day")
    assert not data["day"].duplicated().any() and (data["asof_day"] <= data["day"] - pd.Timedelta(days=2)).all()
    assert data.groupby("split")["count"].agg(["size", "sum"]).loc["evaluation"].tolist() == [383, 139]
    assert data.groupby("split")["count"].agg(["size", "sum"]).loc["extension"].tolist() == [93, 10]
    mu, y = data["mu"].to_numpy(), data["count"].to_numpy()
    current_log_mu = np.log(mu)
    historical = pd.Series(current_log_mu).shift(1).rolling(28, min_periods=1).median().to_numpy()
    trend = current_log_mu - np.where(np.isfinite(historical), historical, current_log_mu)
    x = np.column_stack([np.ones(len(data)), logit(probability(mu)), trend])
    val = data["split"].eq("validation").to_numpy()
    scale = float(y[val].sum() / mu[val].sum())
    optimum = minimize_scalar(lambda a: negbin(mu[val], y[val], a)[0].mean(), bounds=(1e-8, 4), method="bounded")
    assert optimum.success
    alpha = float(optimum.x if optimum.fun < poisson(mu[val], y[val]).mean() else 0)
    fixed = {"poisson": (poisson(mu, y), probability(mu), mu),
             "poisson_scaled": (poisson(mu * scale, y), probability(mu * scale), mu * scale),
             "negative_binomial": (*negbin(mu, y, alpha), mu)}
    parameters = {"poisson_scaled":scale, "negative_binomial_dispersion":alpha}
    for name, features in (("hurdle", x[:, :2]), ("hurdle_trend", x)):
        anchor = np.zeros(features.shape[1] + 1)
        anchor[1] = 1

        def target(beta):
            nll, _, _ = hurdle(mu[val], y[val], features[val], beta)
            return nll.mean() + 0.02 * np.sum((beta - anchor) ** 2)

        fit = minimize(target, anchor, method="L-BFGS-B", bounds=[(-3,3)] * len(anchor))
        assert fit.success
        fixed[name] = hurdle(mu, y, features, fit.x)
        parameters[name] = fit.x.tolist()
    (out / "locked_2022_parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    runs = []
    for model, (nll, pa, mean) in fixed.items():
        assert np.isfinite(nll).all() and ((0 < pa) & (pa < 1)).all()
        runs.append(data.assign(model=model, count_nll=nll, occurrence_brier=(pa - (y>0)) ** 2,
                                mean_count=mean, occurrence_probability=pa))
    days = pd.concat(runs, ignore_index=True)
    reference = days.loc[days["model"].eq("poisson"), ["day", "count_nll"]].rename(columns={"count_nll":"reference"})
    scores = []
    for (split, model), part in days.groupby(["split", "model"]):
        part = part.merge(reference, on="day", validate="one_to_one")
        lo, hi = _bootstrap(part, "count_nll", "reference")
        scores.append({"split":split, "model":model, "days":len(part), "observed":part["count"].sum(),
                       "predicted":part["mean_count"].sum(), "count_nll":part["count_nll"].mean(),
                       "brier":part["occurrence_brier"].mean(), "delta_vs_poisson":(part["count_nll"]-part["reference"]).mean(),
                       "ci_low":lo, "ci_high":hi})
    days.to_csv(out / "daily_scores.csv", index=False)
    pd.DataFrame(scores).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out.resolve())
