"""Calibrate daily regional occurrence on fixed XYZ regions without target-day data."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "dongtan_deep_experiments_20261205/cross_view"))
from paired_effects import paired_interval
from run_causal_fusion import CACHE, PROJECT, load


EPSILON = 1e-12
RECENT_WINDOW = 120
PRIOR_EXPOSURE = 10.0
SAME_STATE_EXPOSURE = 5.0
CANDIDATES = ("raw_poisson", "frozen_count_scale", "frozen_hurdle", "frozen_regional_cloglog",
              "online_gamma_count", "online_gamma_sparse", "online_gamma_operations")


def neg_region_logloss(probability, observed):
    risk = np.clip(probability, EPSILON, 1 - EPSILON)
    return -observed * np.log(risk) - (1 - observed) * np.log1p(-risk)


def poiss(intensity):
    return -np.expm1(-intensity)


def exact_target_domain(events, rates):
    with np.load(CACHE / "axes.npz") as edge_arrays:
        axis_keys = {"local_x_m":"x_edges", "local_y_m":"y_edges", "z_m":"z_edges"}
        inside = np.ones(len(events), dtype=bool)
        for position, edge_key in axis_keys.items():
            edges = edge_arrays[edge_key]
            # The spatial scorer assigns an upper-edge event to the final voxel.
            inside &= events[position].between(edges[0], edges[-1]).to_numpy()
    scoped = events.loc[inside]
    prior_counts = events.loc[events["energy_j"].ge(10_000)].groupby("day").size().reindex(rates.index,fill_value=0)
    counts = scoped.loc[scoped["energy_j"].ge(10_000)].groupby("day").size().reindex(rates.index,fill_value=0)
    np.testing.assert_array_equal(counts, rates["count"])
    return scoped, int(prior_counts.ne(counts).sum())


def compute_metadata(events, rates):
    dates = rates.index.to_numpy(dtype="datetime64[D]")
    high = np.sort(events.loc[events["energy_j"].ge(10_000), "day"].to_numpy(dtype="datetime64[D]"))
    # Target D sees high-energy records in the inclusive calendar span D−60 through D−2.
    prev = np.searchsorted(high, dates - np.timedelta64(2, "D"), side="right")
    start = np.searchsorted(high, dates - np.timedelta64(60, "D"), side="left")
    raw = pd.read_csv(PROJECT / "data/reference/production_daily.csv", parse_dates=["source_day"])
    raw["day"] = raw["source_day"] + pd.Timedelta(days=2)
    assert raw["day"].is_unique
    production = raw.set_index("day").reindex(rates.index)
    states = np.select([production["advance_valid"].ne(1),
                        production["opinion_valid"].eq(1) & production["production_opinion"].eq("停止生产"),
                        production["advance_m"].eq(0)], ["unknown", "reported_stop", "zero_other"], default="advancing")
    return rates[["count", "mu", "split", "asof_day"]].assign(recent_cd=prev - start,
        support=np.where(prev - start < 5, "lt5", "at_least5"), operation=states,
        report_source_day=production["source_day"].to_numpy())


@dataclass
class Frozen:
    count_scale: float
    hurdle_probability: list
    hurdle_multiplicity: float
    region_shape: list


def fit_frozen(days, region):
    mu = days["mu"].to_numpy()
    count = days["count"].to_numpy()
    active = count > 0
    base_odds = logit(np.clip(poiss(mu), EPSILON, 1 - EPSILON))

    def fit_event(coeff):
        b0, b1 = coeff
        probability = expit(b0 + b1 * base_odds)
        return neg_region_logloss(probability, active.astype(int)).mean() + 0.01 * (b0**2 + (b1 - 1)**2)

    # Coherent count hurdle: N=0 or N=1+Poisson(k*mu). All geography remains in the frozen p(X,Y,Z).
    hurdle = minimize(fit_event, [0.0, 1.0], method="L-BFGS-B", bounds=[(-2, 2), (0.25, 2)])
    assert hurdle.success
    mult = (float(np.sum(count[active] - 1)) + 2.0) / (float(mu[active].sum()) + 5.0)
    values = region["conditional_mass"].to_numpy() * region["count_mean"].to_numpy()
    label = region["observed"].astype(int).to_numpy()

    def fit_regions(coeff):
        intercept, slope = coeff
        probability = poiss(np.exp(intercept) * values ** slope)
        return neg_region_logloss(probability, label).mean() + 0.02 * (intercept**2 + (slope - 1)**2)

    shaped = minimize(fit_regions, [0.0, 1.0], method="L-BFGS-B", bounds=[(-2, 2), (0.25, 2)])
    assert shaped.success
    # A mean-one Gamma prior with exposure 2 avoids a degenerate zero from the event-free half-year.
    count_scale = float((count.sum()+2) / (mu.sum()+2))
    return Frozen(count_scale, hurdle.x.tolist(), mult, shaped.x.tolist())


def gamma_count_policy(days, window=RECENT_WINDOW, exposure=PRIOR_EXPOSURE):
    if not days.index.is_unique or days.index.hasnans:
        raise ValueError("Rolling calibration requires one dated record per day")
    ordered = days.sort_index()
    dates = ordered.index
    first = dates.searchsorted(dates - pd.Timedelta(days=window + 1), side="left")
    last_known = dates - pd.Timedelta(days=2)
    stop = dates.searchsorted(last_known, side="right")
    records = []
    for i, (date, now) in enumerate(ordered.iterrows()):
        known = ordered.iloc[first[i]:stop[i]]
        alpha = exposure + known["count"].sum()
        beta = exposure + known["mu"].sum()
        records.append({"day": date, "known_max": known.index.max(), "known_days": len(known),
                        "state_max": last_known[i], "alpha_count": alpha, "beta_count": beta,
                        **state_parameters(known, now, alpha, beta)})
    updates = pd.DataFrame(records).set_index("day")
    assert (updates["known_max"].isna() | (updates["known_max"] <= updates.index - pd.Timedelta(days=2))).all()
    return updates.reindex(days.index)


def state_parameters(known, now, pooled_alpha, pooled_beta):
    params = {}
    for label, col in (("sparse", "support"), ("operations", "operation")):
        if now[col] == "unknown":
            # Both parameters matter to Gamma–Poisson occurrence probabilities.
            alpha, beta, n = pooled_alpha, pooled_beta, len(known)
        else:
            match = known.loc[known[col].eq(now[col])]
            alpha = SAME_STATE_EXPOSURE * (pooled_alpha / pooled_beta) + match["count"].sum()
            beta = SAME_STATE_EXPOSURE + match["mu"].sum()
            n = len(match)
        params[f"alpha_{label}"] = alpha
        params[f"beta_{label}"] = beta
        params[f"observed_days_{label}"] = n
    return params


def forecasts(frame, pars):
    mu = frame["count_mean"].to_numpy()
    mass = frame["conditional_mass"].to_numpy()
    zone_mean = mu * mass
    hurdle_intercept, hurdle_slope = pars.hurdle_probability
    presence = expit(hurdle_intercept + hurdle_slope * logit(np.clip(poiss(mu), EPSILON, 1 - EPSILON)))
    intercept, slope = pars.region_shape
    probabilities = {"raw_poisson": poiss(zone_mean), "frozen_count_scale": poiss(pars.count_scale * zone_mean),
                    "frozen_hurdle": presence * (1.0 - (1.0 - mass) * np.exp(-pars.hurdle_multiplicity * zone_mean)),
                    "frozen_regional_cloglog": poiss(np.exp(intercept) * zone_mean**slope)}
    domain = {"raw_poisson": poiss(mu), "frozen_count_scale": poiss(pars.count_scale * mu), "frozen_hurdle": presence}
    for label in ("count", "sparse", "operations"):
        def gamma_at(intensity):
            return -np.expm1(-frame[f"alpha_{label}"].to_numpy() * np.log1p(intensity/frame[f"beta_{label}"].to_numpy()))
        probabilities[f"online_gamma_{label}"] = gamma_at(zone_mean)
        domain[f"online_gamma_{label}"] = gamma_at(mu)
    assert set(probabilities) == set(CANDIDATES)
    for model, p_domain in domain.items():
        assert (probabilities[model] <= p_domain + 1e-12).all()
    rows = []
    actual = frame["observed"].astype(int).to_numpy()
    for model, probability in probabilities.items():
        split = frame.copy()
        split["calibration"] = model
        split["risk"] = probability
        split["full_domain_risk"] = domain.get(model, np.full(len(frame), np.nan))
        split["brier"] = (probability-actual)**2
        split["log_loss"] = neg_region_logloss(probability, actual)
        nested = split.pivot(index=["day","region","model"],columns="budget",values="risk")
        assert (nested[1] <= nested[5] + 1e-12).all()
        rows.append(split)
    return pd.concat(rows, ignore_index=True)


def classify_scores(scores):
    groups = [scores.assign(slice="all")]
    for base in ("support", "operation"):
        groups.append(scores.assign(slice=base + ":" + scores[base]))
    rows = []
    for key, group in pd.concat(groups).groupby(["split", "region", "budget", "model", "slice"], sort=True):
        reference = group.loc[group["calibration"].eq("raw_poisson")].set_index("day").sort_index()
        for model, part in group.groupby("calibration"):
            candidate = part.set_index("day").sort_index()
            np.testing.assert_array_equal(candidate.index, reference.index)
            np.testing.assert_array_equal(candidate["observed"], reference["observed"])
            for metric in ("brier", "log_loss"):
                difference = candidate[metric] - reference[metric]
                lo, hi = paired_interval(pd.Series(candidate.index, index=candidate.index), difference)
                rows.append(dict(zip(("split", "region", "budget", "spatial_model", "slice"), key),
                    calibration=model, days=len(candidate), events_days=int(candidate["observed"].sum()),
                    expected_days=candidate["risk"].sum(), metric=metric, baseline=reference[metric].mean(),
                    score=candidate[metric].mean(), difference=difference.mean(), ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def validate_causality(days, original):
    # Perturb outcomes on both excluded days. Checking all days rules out silent current/D−1 fitting.
    for target in days.index:
        altered = days.copy()
        altered.loc[altered.index >= target - pd.Timedelta(days=1), "count"] += 999
        date = target - pd.Timedelta(days=2)
        recent = altered.loc[altered.index.to_series().between(date-pd.Timedelta(days=RECENT_WINDOW-1), date)]
        a = PRIOR_EXPOSURE + recent["count"].sum()
        b = PRIOR_EXPOSURE + recent["mu"].sum()
        result = {"alpha_count":a,"beta_count":b,**state_parameters(recent, altered.loc[target], a, b)}
        np.testing.assert_allclose([original.at[target, key] for key in result],list(result.values()),atol=1e-13)


def calibration_sensitivity(days, target):
    base = target.loc[target["model"].eq("corrected") & target["region"].eq("corrected")].copy()
    raw = base["probability"].to_numpy()
    labels = base["observed"].astype(int).to_numpy()
    local_intensity = base["conditional_mass"].to_numpy() * base["count_mean"].to_numpy()
    reference = neg_region_logloss(raw,labels)
    outputs = []
    for window in (60,120,180):
        for exposure in (5.0,10.0,20.0):
            rule = gamma_count_policy(days,window,exposure)
            params = rule.reindex(base["day"])
            new_risk = -np.expm1(-params["alpha_operations"].to_numpy()*np.log1p(local_intensity / params["beta_operations"].to_numpy()))
            measures = base.assign(delta=neg_region_logloss(new_risk,labels)-reference)
            for (split,budget), subset in measures.groupby(["split","budget"]):
                outputs.append({"split":split,"budget":budget,"window_days":window,"prior_exposure":exposure,
                                "n_days":len(subset),"delta_log_loss":subset["delta"].mean()})
    return pd.DataFrame(outputs)


def run(validation, out):
    out.mkdir(parents=True, exist_ok=False)
    h, rates = load()
    scoped, broader_mismatch = exact_target_domain(h, rates)
    broader = compute_metadata(h, rates)
    info = compute_metadata(scoped, rates)
    updates = gamma_count_policy(info)
    validate_causality(info, updates)
    data = pd.concat([pd.read_csv(validation, parse_dates=["day"]), pd.read_csv(
        ROOT / "dongtan_mainline_review_20261205/alerts/results/all_day_predictions.csv", parse_dates=["day"])], ignore_index=True)
    keys = ["day", "region", "budget", "model"]
    assert not data.duplicated(keys).any()
    assert set(data["day"]) == set(info.index)
    data = data.join(info[["recent_cd", "support", "operation", "report_source_day"]], on="day", validate="many_to_one")
    data = data.join(updates, on="day", validate="many_to_one")
    assert data.groupby(["region","budget","model"])["day"].size().eq(841).all()
    anchor = data.loc[data["split"].eq("validation")]
    first = anchor["day"].le("2022-06-29")
    tune_part = info.index <= pd.Timestamp("2022-06-29")
    interim = fit_frozen(info.loc[tune_part], anchor.loc[first & anchor["model"].eq("corrected")])
    internal = forecasts(anchor.loc[anchor["day"].between("2022-07-01","2022-12-30")], interim).assign(split="2022_H2_internal")
    # Sharpening cannot be calibrated from 2023 or extension observations. Select on the early release only.
    eligible = internal.loc[internal["model"].eq("corrected")]
    comparison = eligible.groupby("calibration")[["log_loss","brier"]].mean().sort_values("log_loss")
    selected = str(comparison.index[0])
    freeze_cutoff = pd.Timestamp("2022-12-30")
    frozen = fit_frozen(info.loc[info.index <= freeze_cutoff],
        anchor.loc[anchor["day"].le(freeze_cutoff) & anchor["model"].eq("corrected")])
    test = forecasts(data.loc[data["split"].ne("validation")], frozen)
    raw = test.loc[test["calibration"].eq("raw_poisson")]
    np.testing.assert_allclose(raw["risk"], raw["probability"], rtol=0, atol=1e-12)
    all_scores = pd.concat([internal,test],ignore_index=True)
    summary = classify_scores(all_scores)
    all_scores.to_csv(out / "regional_forecasts.csv", index=False)
    summary.to_csv(out / "regional_summary.csv", index=False)
    calibration_sensitivity(info, data.loc[data["split"].ne("validation")]).to_csv(out / "operation_sensitivity.csv", index=False)
    updates.to_csv(out / "daily_update_audit.csv")
    info.to_csv(out / "daily_covariates.csv")
    comparison.to_csv(out / "2022_halfyear_selection.csv")
    audit = {"frozen_interim":interim.__dict__,"interim_fit_cutoff":"2022-06-29","frozen_through_2022":frozen.__dict__,
             "frozen_fit_cutoff":"2022-12-30","selected_2022_h2":selected,
             "calibration_2022_halfyear_counts":{"count_first_available_window":int(info.loc[tune_part,"count"].sum()),
                 "count_second_selection_window":int(info.loc[info.index.to_series().between("2022-07-01","2022-12-30"),"count"].sum())},
             "raw_study_domain_target_count_mismatch_days":broader_mismatch,
             "target_count_mismatch_days_after_xyz_edges":0,
             "state_rows_changed_by_scoping":info.loc[info["support"].ne(broader["support"])].groupby("split").size().to_dict(),
             "emphasis":"1% and 5% regions each kept fixed for every candidate and model within that day",
             "target_day_labels_excluded":True,"previous_day_labels_excluded":True,"future_outcome_corruption_tests":len(info),
             "region_row_counts":data.groupby("split").size().to_dict(),"score_rows":len(all_scores),
             "monitoring":"recorded catalogue; no direct validation of 24-hour independent capture",
             "rare_state_predefined":"fewer than 5 C+D in D−60 through D−2", "rolling_window": RECENT_WINDOW,
             "network_training":False,"uncertainty":"month block resampling; few months in extension"}
    (out / "protocol_and_checks.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:audit[k] for k in ("selected_2022_h2","frozen_through_2022","region_row_counts")}))
    print(summary.query("region == 'corrected' and spatial_model == 'corrected' and slice == 'all' and metric == 'log_loss'")
          [["split","budget","calibration","events_days","score","difference","ci_lo","ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--validation", type=Path, required=True)
    arg.add_argument("--out", type=Path, required=True)
    options = arg.parse_args()
    run(options.validation, options.out.resolve())
