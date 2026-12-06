"""Closeout test for operation-conditioned regional risk near a documented restart."""

from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "dongtan_validation_optimization_20261205/risk/results_exact"
sys.path.insert(0, str(ROOT / "dongtan_deep_experiments_20261205/cross_view"))
from paired_effects import paired_interval


WAIT_DAYS = 7
SHOULDER_DAYS = 3
PRIOR_EVENTS = 4
CLIP_MULTIPLIER = (0.5, 2.0)
LOCK_DATE = pd.Timestamp("2022-12-30")
CONTROL = "production_update"
MODELS = (CONTROL, "restart_bridge", "restart_sparse_bridge", "frozen_prior_ratio", "delayed_prior_ratio")


def digest(path):
    with path.open("rb") as file:
        return sha256(file.read()).hexdigest()


def define_state(operations, days):
    """Use only the current and preceding issue-date fields, all observed as of D−2."""
    ops = np.asarray(operations)
    active = ops == "advancing"
    halted = np.isin(ops, ("reported_stop", "zero_other"))
    explicit = ops == "reported_stop"
    left = np.arange(len(days))
    first = np.concatenate(([False], active[1:] & ~active[:-1]))
    start = np.zeros(len(days), dtype=bool)
    strict = np.zeros(len(days), dtype=bool)
    for i in np.flatnonzero(first & (left >= WAIT_DAYS)):
        days_before = slice(i-WAIT_DAYS, i)
        start[i] = halted[days_before].all()
        strict[i] = explicit[days_before].all()
    source_index = np.maximum.accumulate(np.where(start, left, -1))
    from_restart = np.where(source_index >= 0, left-source_index, -1)
    early = (from_restart >= 0) & (from_restart < SHOULDER_DAYS) & active
    source_date = np.where(early, days[np.maximum(source_index, 0)], np.datetime64("NaT"))
    strict_early = np.where(early, strict[np.maximum(source_index, 0)], False)
    return pd.DataFrame({"restart_known": start, "restart_shoulder": early, "explicit_stop_shoulder": strict_early,
                         "restart_issue_day": source_date, "since_restart_days": np.where(early, from_restart, -1)})


def load():
    days = pd.read_csv(INPUT / "daily_covariates.csv", parse_dates=["day", "asof_day", "report_source_day"])
    days = days.sort_values("day").reset_index(drop=True)
    assert len(days) == 841 and days["day"].is_unique
    assert days["day"].diff().dropna().eq(pd.Timedelta(days=1)).all()
    valid = days["operation"].ne("unknown")
    assert (days.loc[valid, "report_source_day"] <= days.loc[valid, "day"]-pd.Timedelta(days=2)).all()
    dates = days["day"].to_numpy(dtype="datetime64[D]")
    days = pd.concat([days, define_state(days["operation"], dates)], axis=1)
    frame = pd.read_csv(INPUT / "regional_forecasts.csv", parse_dates=["day", "known_max", "report_source_day"])
    output = []
    for key, name in (("online_gamma_operations", "calibration"), ("raw_poisson", "raw")):
        arm = frame.loc[frame["region"].eq("corrected") & frame["model"].eq("corrected") & frame["calibration"].eq(key)]
        assert not arm.duplicated(["day", "budget"]).any()
        if name == "calibration":
            output.append(arm[["day", "budget", "observed", "captured_events", "risk", "known_max", "alpha_operations",
                               "beta_operations", "conditional_mass", "count_mean"]].rename(columns={"risk":"gamma_risk"}))
        else:
            output.append(arm[["day", "budget", "observed", "risk"]].rename(columns={"risk":"raw_risk"}))
    pair = output[0].merge(output[1], on=["day", "budget", "observed"], validate="one_to_one")
    assert (pair["known_max"] <= pair["day"]-pd.Timedelta(days=2)).all()
    assert len(pair) == 2*(183+383+93)
    days = days.merge(pair.query("budget == 5")[["day", "alpha_operations", "beta_operations"]], on="day", how="left",
                      validate="one_to_one")
    days["mean_gamma_count"] = days["mu"] * days["alpha_operations"] / days["beta_operations"]
    return days, pair


def multipliers(days, cutoff):
    eligible = days["restart_shoulder"] & days["day"].le(cutoff) & days["mean_gamma_count"].notna()
    obs = int(days.loc[eligible, "count"].sum())
    exp = float(days.loc[eligible, "mean_gamma_count"].sum())
    ratio = np.clip((PRIOR_EVENTS+obs)/(PRIOR_EVENTS+exp), *CLIP_MULTIPLIER)
    return float(ratio), int(eligible.sum()), obs, exp


def checks(days):
    dates = days["day"].to_numpy(dtype="datetime64[D]")
    operations = days["operation"].to_numpy()
    source = days["report_source_day"].to_numpy(dtype="datetime64[D]")
    comparisons = 0
    for i, target in enumerate(days["day"]):
        known = target-pd.Timedelta(days=2)
        cutoff = min(known, LOCK_DATE)
        before_a = multipliers(days, known)
        before_b = multipliers(days, cutoff)
        altered_reports = np.where(source > np.datetime64(known), "advancing", operations)
        new_state = define_state(altered_reports, dates)
        assert new_state.loc[i, "restart_shoulder"] == days.loc[i, "restart_shoulder"]
        a = new_state.loc[i, "restart_issue_day"]
        b = days.loc[i, "restart_issue_day"]
        assert (pd.isna(a) and pd.isna(b)) or a == b
        counterfactual = days.assign(count=np.where(days["day"].gt(known), days["count"]+100, days["count"]),
                                     mean_gamma_count=np.where(days["day"].gt(known), 50.0, days["mean_gamma_count"]),
                                     restart_shoulder=new_state["restart_shoulder"])
        assert before_a == multipliers(counterfactual, known)
        assert before_b == multipliers(counterfactual, cutoff)
        comparisons += 1
    return comparisons


def logloss(p, y):
    p = np.clip(p, 1e-12, 1-1e-12)
    return -np.where(y, np.log(p), np.log1p(-p))


def scores_for(frame):
    base = frame["gamma_risk"]
    raw = frame["raw_risk"]
    shoulder = frame["restart_shoulder"]
    new = {CONTROL: base, "restart_bridge": np.where(shoulder, base+0.5*np.maximum(raw-base, 0), base),
           "restart_sparse_bridge": np.where(shoulder & frame["recent_cd"].lt(5), base+0.5*np.maximum(raw-base, 0), base)}
    for model in ("frozen_prior_ratio", "delayed_prior_ratio"):
        scale = np.where(shoulder, frame[model], 1)
        alpha, beta_parameter = frame["alpha_operations"], frame["beta_operations"]
        region_exposure = frame["count_mean"]*frame["conditional_mass"]*scale
        new[model] = -np.expm1(-alpha*np.log1p(region_exposure/beta_parameter))
    all_scores = []
    for model, p in new.items():
        other = frame.assign(risk=p, method=model, brier=(p-frame["observed"])**2, logloss=logloss(p, frame["observed"]))
        nested = other.pivot(index="day", columns="budget", values="risk")
        assert (nested[1] <= nested[5]+1e-12).all()
        all_scores.append(other)
    return pd.concat(all_scores, ignore_index=True)


def classes(frame):
    return pd.concat([frame.assign(stratum="all"),
                      frame.loc[frame["restart_shoulder"]].assign(stratum="restart"),
                      frame.loc[frame["explicit_stop_shoulder"]].assign(stratum="after_explicit_stop"),
                      frame.loc[frame["restart_shoulder"] & frame["recent_cd"].lt(5)].assign(stratum="restart_sparse"),
                      frame.loc[frame["recent_cd"].lt(5)].assign(stratum="sparse_all")])


def exact_interval(positives, cases):
    if cases == 0:
        return np.nan, np.nan
    left = 0 if positives == 0 else beta.ppf(0.025, positives, cases-positives+1)
    right = 1 if positives == cases else beta.ppf(0.975, positives+1, cases-positives)
    return left, right


def coverage(days, scores):
    base = scores.query("method == @CONTROL and budget == 5").set_index("day")
    rows = []
    for split in ("validation", "evaluation", "extension"):
        observed = days.loc[days["split"].eq(split)]
        if split == "validation":
            observed = observed.loc[observed["day"].ge("2022-07-01") & observed["day"].le(LOCK_DATE)]
        for scope, index in (("restart", observed["restart_shoulder"]), ("explicit", observed["explicit_stop_shoulder"]),
                             ("advance_not_restart", observed["operation"].eq("advancing") & ~observed["restart_shoulder"])):
            group = observed.loc[index]
            regions = base.reindex(group["day"])
            episodes = group.loc[group["restart_shoulder"], "restart_issue_day"].nunique()
            episode_values = regions.loc[regions["restart_issue_day"].notna()].groupby("restart_issue_day")["observed"].max()
            low, high = exact_interval(int(episode_values.sum()), int(episodes))
            rows.append({"split":split, "scope":scope, "days_exposed":len(group), "episodes":episodes,
                         "positive_episodes_5pct":int(episode_values.sum()), "positive_days_5pct":int(regions["observed"].sum()),
                         "expected_days_5pct":float(regions["risk"].sum()), "full_domain_positive_days":int(group["count"].gt(0).sum()),
                         "illustrative_episode_rate_lo":low,"illustrative_episode_rate_hi":high})
    return pd.DataFrame(rows)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    days, pair = load()
    frame = pair.merge(days.drop(columns=["alpha_operations", "beta_operations"]), on="day", validate="many_to_one")
    rules = {"restarts": f"first D−2 advance after at least {WAIT_DAYS} consecutive known no-advance days; forecast shoulder {SHOULDER_DAYS} calendar days and currently advancing",
             "no_advance": "known zero_other or reported_stop; unknown breaks a series; stricter seven reported-stop days subgroup",
             "ratio": f"weak anchored mean multiplier with {PRIOR_EVENTS} prior events and same prior exposure, clipped {CLIP_MULTIPLIER}",
             "bridge": "half of the upward difference from the established production-updated risk to archived uncalibrated raw probability; only during the shoulder",
             "pre2023_choice": "mean 2022 H2 equal-day equally-weighted 1%/5% region log loss with forward D−2 ratio. If <2 exposed restart episodes or <2 positive restart episodes in 2022 it remains an exploratory shoulder test.",
             "scope": "post-study closure diagnostic with definitions fixed before reading paired performance; later use the minimum of D−2 and 2022-12-30 for frozen fit",
             "input_hashes": {name:digest(INPUT/name) for name in ("daily_covariates.csv", "regional_forecasts.csv")}}
    (out/"protocol.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")
    audited = checks(days)
    frame["frozen_prior_ratio"] = [multipliers(days,min(d-pd.Timedelta(days=2),LOCK_DATE))[0] for d in frame["day"]]
    frame["delayed_prior_ratio"] = [multipliers(days,d-pd.Timedelta(days=2))[0] for d in frame["day"]]
    scores = scores_for(frame)
    reference = scores.query("method == @CONTROL")[["day","budget","logloss","brier"]].rename(
        columns={"logloss":"ref_logloss","brier":"ref_brier"})
    scores = scores.merge(reference, on=["day","budget"], validate="many_to_one")
    scores["logloss_change"] = scores["logloss"]-scores["ref_logloss"]
    scores["brier_change"] = scores["brier"]-scores["ref_brier"]
    by = scores.loc[scores["day"].le(LOCK_DATE)].groupby("method", sort=False)["logloss"].mean()
    by.rename("2022_H2_mean_logloss").sort_values(kind="stable").to_csv(out/"pre2023_selection.csv")
    dev_cov = coverage(days, scores)
    dev_cov.to_csv(out/"restart_coverage.csv", index=False)
    observed = dev_cov.query("split == 'validation' and scope == 'restart'").iloc[0]
    eligible = bool(observed["episodes"]>=2 and observed["positive_episodes_5pct"]>=2)
    group = classes(scores)
    records = []
    for (split,budget,stratum,method), rows in group.groupby(["split","budget","stratum","method"]):
        lo, hi = paired_interval(rows["day"], rows["logloss_change"])
        records.append({"split":split,"budget":budget,"stratum":stratum,"method":method,"days":len(rows),
                        "positive_days":int(rows["observed"].sum()),"expected_days":float(rows["risk"].sum()),
                        "logloss":rows["logloss"].mean(),"delta":rows["logloss_change"].mean(),"lo":lo,"hi":hi,
                        "brier":rows["brier"].mean(),"delta_brier":rows["brier_change"].mean()})
    result = pd.DataFrame(records)
    result.to_csv(out/"paired_summary.csv", index=False)
    scores.to_csv(out/"daily_scores.csv", index=False)
    days.to_csv(out/"operation_state.csv", index=False)
    factor,n,yes,expected = multipliers(days,LOCK_DATE)
    audit = {"atomic_corruption_checked_days":audited,"pre2023_coverage_rule_met":eligible,
             "best_validation_diagnostic":str(by.idxmin()),"official_choice":str(by.idxmin()) if eligible else CONTROL,
             "frozen_restart_ratio":factor,"pre2023_restart_days_for_fit":n,"pre2023_restart_domain_event_count":yes,
             "pre2023_restart_expected_domain_events":expected, "paired_days":len(frame)//2}
    (out/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(dev_cov.to_string(index=False))
    print(json.dumps(audit,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    main(args.out.resolve())
