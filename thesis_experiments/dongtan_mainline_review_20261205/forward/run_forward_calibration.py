"""Audit fixed and expanding model choices on a common D−2 earthquake stream."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp, softmax
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "dongtan_deep_experiments_20261205" / "cross_view"
sys.path.insert(0, str(PREVIOUS))
from run_causal_fusion import CACHE, FLOOR, PROJECT, load, mass_change, prepare, projections


FIXED = "all_views_rate_gated"
ARMS = ("baseline", "xy_only", "xz_yz_given_xy", "joint_kde", "all_views", FIXED,
        "all_views_multienergy", "all_views_front_shift")
POOL = ("baseline", "xz_yz_given_xy", "joint_kde", "all_views", FIXED, "all_views_multienergy")
METRICS = ("xyz_nll", "xy_nll", "z_given_xy_nll", "xz_nll", "yz_nll")
CHOICES = ("expanding_select", "rolling120_select", "state_rolling120_select", "pool_rolling120")


def setup():
    with np.load(CACHE / "axes.npz") as source:
        edges = tuple(source[f"{axis}_edges"] for axis in "zyx")
    z, y, x = [np.diff(e) for e in edges]
    volume = z[:, None, None] * y[None, :, None] * x[None, None, :]
    days = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    fields = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    frozen = json.loads((PREVIOUS / "results/frozen_weights.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(PROJECT / "data/reference/production_daily.csv", parse_dates=["source_day"]).set_index("source_day")
    assert raw.index.is_unique
    shift = pd.Timedelta(days=2)
    report = pd.DataFrame(index=raw.index + shift)
    report["advance"] = np.select([raw["advance_valid"].ne(1), raw["advance_m"].eq(0)], ["unknown", "zero"], "positive")
    report["status"] = np.where(raw["opinion_valid"].eq(1), raw["production_opinion"], "unknown")
    report["d2_advance_m"] = raw["advance_m"].to_numpy()
    report["d2_cumulative_m"] = raw["cumulative_m"].to_numpy()
    report["report_day"] = raw.index
    report.index.name = "day"
    return edges, volume, days, fields, frozen, report


def archive_validation(edges, volume, days, fields, frozen, events, rates):
    output = []
    for day, raw in zip(days, fields, strict=True):
        if day["split"] != "validation":
            continue
        current = pd.Timestamp(day["date"])
        q = np.maximum(raw.astype(np.float64), FLOOR)
        q /= q.sum()
        dated = pd.DataFrame(day["events"]).assign(split="validation", day=current)
        cells = tuple(np.asarray(dated["cell"].tolist(), dtype=int).T)
        effects, active = prepare(q, current, edges, events, volume, rates)
        for arm in ARMS:
            weight = frozen.get(arm, 0.0)
            p = mass_change(q, effects.get(arm), weight if active.get(arm) else 0, arm)
            values = projections(p, volume, cells, edges, hits=True)
            output.append(dated.drop(columns=["position_zyx", "cell"]).assign(arm=arm, weight=weight, **values))
    result = pd.concat(output, ignore_index=True)
    frozen_reference = pd.read_csv(PREVIOUS / "results/validation_scores.csv")
    for arm, group in result.groupby("arm"):
        weight = frozen.get(arm, 0.0)
        row = frozen_reference.query("arm == @arm and weight == @weight") if arm != "baseline" else frozen_reference.query("weight == 0").iloc[:1]
        np.testing.assert_allclose(group["xyz_nll"].mean(), row["nll"].iloc[0], atol=1e-10, rtol=0)
    return result


def historical_weights(history, day, state, recent_only):
    cutoff = day - pd.Timedelta(days=2)
    available = history.loc[history.index <= cutoff]
    assert len(available) > 0 and available.index[-1] <= cutoff
    recent = available.loc[available.index >= cutoff - pd.Timedelta(days=119)] if recent_only else available
    if len(recent) < 12:
        recent = available.iloc[-min(12, len(available)):]
    mean = recent[list(POOL)].mean()
    matched = recent.loc[recent["advance"].eq(state)] if state in {"zero", "positive"} else recent.iloc[:0]
    same_n = len(matched)
    local_mean = (recent[list(POOL)].mean() * 12 + matched[list(POOL)].sum()) / (12 + same_n)
    return available, recent, mean, local_mean, same_n


def select(history, day, state):
    available, _, overall, _, _ = historical_weights(history, day, state, False)
    _, recent, recent_mean, conditioned, n = historical_weights(history, day, state, True)
    finite = (overall, recent_mean, conditioned)
    discrete = [signal.sort_values(kind="stable").index[0] for signal in finite]
    weights = softmax(-8 * recent_mean.to_numpy())
    selected = dict(zip(CHOICES[:-1], discrete, strict=True))
    return selected, dict(zip(POOL, weights, strict=True)), available.index[-1], len(available), len(recent), n


def re_score_archive(candidates, metadata, report):
    hist = candidates.pivot(index=["day", "event_id"], columns="arm", values="xyz_nll").groupby("day").mean().join(report[["advance"]])
    assert hist[list(ARMS)].notna().all().all() and hist.index.is_monotonic_increasing
    past = candidates.loc[candidates["split"].eq("validation"), ["day", "event_id"]].drop_duplicates()
    assert len(past) == 36
    replays, decisions = [], []
    targets = candidates.loc[~candidates["split"].eq("validation")]
    for day, cases in targets.groupby("day"):
        assert isinstance(day, pd.Timestamp)
        subset = metadata.loc[metadata["day"].eq(day)].iloc[0]
        state = report.at[day, "advance"] if day in report.index else "unknown"
        decision, weighted, last_day, n, n_recent, n_same = select(hist, day, state)
        # Deliberately corrupt today's and future score rows. All rules must produce the same decision and weights.
        altered = hist.copy()
        altered.loc[altered.index > day - pd.Timedelta(days=2), list(POOL)] *= -100
        control = select(altered, day, state)
        assert control[0] == decision and control[1] == weighted and control[2:] == (last_day, n, n_recent, n_same)
        audit = {"split":subset["split"], "day":day, "last_label_day":last_day, "n_active_days":n, "n_recent_active_days":n_recent,
                 "n_recent_matching_advance":n_same, "advance":state, **decision,
                 **{f"pool_weight_{arm}":weight for arm, weight in weighted.items()}}
        decisions.append(audit)
        for policy, arm in decision.items():
            replays.append(cases.loc[cases["arm"].eq(arm)].assign(arm=policy, selected_arm=arm))
        mix = cases.loc[cases["arm"].eq(FIXED)].copy().assign(arm=CHOICES[-1], selected_arm="mixture")
        # Pool on the density scale. Conditional height follows the mixture's joint/XY ratio.
        for metric in ("xyz_nll", "xy_nll", "xz_nll", "yz_nll"):
            wide = cases.pivot(index="event_id", columns="arm", values=metric)
            vals = wide.loc[mix["event_id"], list(POOL)].to_numpy()
            mix[metric] = -logsumexp(-vals + np.log(list(weighted.values()))[None, :], axis=1)
        mix["z_given_xy_nll"] = mix["xyz_nll"] - mix["xy_nll"]
        mix[["hit1", "hit5"]] = np.nan
        replays.append(mix)
    return pd.concat([targets, *replays], ignore_index=True), pd.DataFrame(decisions)


def replay_pool(scores, decisions, edges, volume, days, fields, frozen, events, rates):
    output = []
    for day, raw in zip(days, fields, strict=True):
        if day["split"] == "validation":
            continue
        date = pd.Timestamp(day["date"])
        chosen = decisions.loc[decisions["day"].eq(date)].iloc[0]
        q = np.maximum(raw.astype(np.float64), FLOOR)
        q /= q.sum()
        effects, active = prepare(q, date, edges, events, volume, rates)
        mixed = np.zeros_like(q)
        for arm in POOL:
            weight = frozen.get(arm, 0.0)
            forecast = mass_change(q, effects.get(arm), weight if active.get(arm) else 0, arm)
            mixed += chosen[f"pool_weight_{arm}"] * forecast
        np.testing.assert_allclose(mixed.sum(), 1.0, atol=1e-10, rtol=0)
        labels = pd.DataFrame(day["events"])
        cells = tuple(np.asarray(labels["cell"].tolist(), dtype=int).T)
        output.append(labels[["event_id"]].assign(**projections(mixed, volume, cells, edges, hits=True)))
    fields = pd.concat(output, ignore_index=True).set_index("event_id")
    is_pool = scores["arm"].eq(CHOICES[-1])
    mixed = scores.loc[is_pool]
    targets = fields.loc[mixed["event_id"]]
    np.testing.assert_allclose(mixed[list(METRICS)], targets[list(METRICS)], atol=1e-9, rtol=0)
    scores["hit1"] = scores["hit1"].astype("boolean")
    scores["hit5"] = scores["hit5"].astype("boolean")
    scores.loc[is_pool, ["hit1", "hit5"]] = targets[["hit1", "hit5"]].to_numpy()
    return scores


def intervals(group, diff):
    summary = group.assign(delta=diff).groupby(group["day"].dt.to_period("M"))["delta"].agg(["sum", "size"])
    if len(summary) < 3:
        return [np.nan, np.nan]
    draw = np.random.default_rng(20261205).integers(len(summary), size=(4000, len(summary)))
    sample = summary["sum"].to_numpy()[draw].sum(axis=1) / summary["size"].to_numpy()[draw].sum(axis=1)
    return np.quantile(sample, [.025, .975])


def summarize(scores):
    control = scores.loc[scores["arm"].eq("baseline"), ["event_id", "xyz_nll"]].rename(columns={"xyz_nll":"base"})
    frozen = scores.loc[scores["arm"].eq(FIXED), ["event_id", "xyz_nll"]].rename(columns={"xyz_nll":"fixed"})
    scored = scores.merge(control, on="event_id", validate="many_to_one").merge(frozen, on="event_id", validate="many_to_one")
    rows = []
    for split, group in scored.groupby("split"):
        slices = {"all":group, "d_only":group.loc[group["band"].eq(3)]}
        if split == "evaluation":
            slices |= {f"advance_{state}":part for state, part in group.groupby("advance", dropna=False)}
            slices |= {f"reported_{state}":part for state, part in group.groupby("status", dropna=False)}
            slices |= {f"fwd_{span}":part for span, part in group.groupby("calendar_segment")}
        for stage, subset in slices.items():
            for arm, part in subset.groupby("arm"):
                delta = part["xyz_nll"] - part["base"]
                inc = part["xyz_nll"] - part["fixed"]
                low, high = intervals(part, delta)
                low_i, high_i = intervals(part, inc)
                rows.append({"split":split, "cohort":stage, "arm":arm, "events":len(part), "active_days":part["day"].nunique(),
                             "xyz_nll":part["xyz_nll"].mean(), "xyz_active_day_nll":part.groupby("day")["xyz_nll"].mean().mean(),
                             "xy_nll":part["xy_nll"].mean(), "z_given_xy_nll":part["z_given_xy_nll"].mean(),
                             "hit1":int(part["hit1"].sum()), "hit5":int(part["hit5"].sum()), "delta_base":delta.mean(),
                             "lo_base":low, "hi_base":high, "delta_fixed_rate_gated":inc.mean(), "lo_fixed":low_i, "hi_fixed":high_i})
    return pd.DataFrame(rows)


def joint_daily(scores, rates):
    rows = []
    for split, group in scores.groupby("split"):
        data = rates.loc[rates["split"].eq(split)].copy()
        data["poisson_nll"] = data["mu"] - data["count"] * np.log(data["mu"]) + gammaln(data["count"] + 1)
        for arm, part in group.groupby("arm"):
            active = part.groupby("day")["xyz_nll"].agg(["sum","size"]).reindex(data.index, fill_value=0)
            np.testing.assert_array_equal(active["size"], data["count"])
            rows.append({"split":split,"arm":arm,"days":len(data),"events":len(part),"count_nll":data["poisson_nll"].mean(),
                         "ordered_xyz_joint_daily_nll":(active["sum"] + data["poisson_nll"]).mean()})
    return pd.DataFrame(rows)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    edges, volume, days, fields, frozen, report = setup()
    events, rates = load()
    validation = archive_validation(edges, volume, days, fields, frozen, events, rates)
    validation.to_csv(out / "reconstructed_2022_scores.csv", index=False)
    archived = pd.read_csv(PREVIOUS / "results/event_scores.csv", parse_dates=["day"])
    candidates = pd.concat([validation, archived], ignore_index=True)
    metadata = candidates[["split","day","event_id"]].drop_duplicates()
    assert not metadata["event_id"].duplicated().any()
    scores, decisions = re_score_archive(candidates, metadata, report)
    decisions.to_csv(out / "daily_choice_cutoffs.csv", index=False)
    scores = replay_pool(scores, decisions, edges, volume, days, fields, frozen, events, rates)
    scores = scores.merge(report.reset_index(), on="day", how="left", validate="many_to_one")
    known = scores["report_day"].notna()
    assert (scores.loc[known, "report_day"] == scores.loc[known, "day"] - pd.Timedelta(days=2)).all()
    assert scores[["hit1","hit5"]].notna().all().all()
    scores["calendar_segment"] = np.select([scores["day"].lt("2023-07-01"), scores["day"].lt("2023-11-01")],
                                          ["2023_01_to_06", "2023_07_to_10"], "2023_11_to_2024_01")
    scores.to_csv(out / "event_scores.csv", index=False)
    table = summarize(scores)
    table.to_csv(out / "summary.csv", index=False)
    joint_daily(scores, rates).to_csv(out / "joint_daily.csv", index=False)
    checks = {"policy_invariance_dates_corrupted_current_and_future_rows":len(decisions),
              "candidate_forecasts":list(ARMS),"selection_goal":"mean NLL per active day; same-day events update together",
              "as_of_days":2,"rolling_window_days":120,"rolling_min_active_days":12,"state_pool_prior_active_days":12,
              "softmax_scale":8,"weights":"frozen 2022 per-candidate; forward selects or pools subsequent methods",
              "pool_field_recomputed":True,"report_causal_only":True,"coverages":"shared XYZ volume ranks",
              "initial_400m":"predates many training outcomes; unavailable as comparable forward 6306 forecasts"}
    (out / "protocol_and_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.query("cohort == 'all'")[["split","arm","xyz_nll","hit1","hit5","delta_base","delta_fixed_rate_gated"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args().out.resolve())
