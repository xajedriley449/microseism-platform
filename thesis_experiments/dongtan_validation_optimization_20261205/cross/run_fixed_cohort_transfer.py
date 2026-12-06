"""Match donor fitting events, receiver histories and targets while perturbing map support and CAD timing."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "dongtan_mainline_review_20261205" / "transfer"
sys.path.insert(0, str(SOURCE))

from run_adaptive_transfer import (
    GRID, MINING_ORDER, THRESHOLDS, _paired_14day_interval, _sha, _top_hits, _write,
    class_stage, contexts, eligible_events, fit_offset, front_factors, inputs,
    local_history, mapped_events, mass_for, ratio, restrict,
)


RADII = (100, 250)
RELEASES = {"end0": (0, ()), "end14": (14, ()), "end30": (30, ()),
            "quarter_missing": (0, (3, 6, 9, 12)), "design_only": (0, tuple(range(1, 13)))}
SCENARIOS = (("static", "static"), *(("lagged_front", release) for release in RELEASES))
RECIPIENTS = MINING_ORDER[1:]
POLICIES = ("baseline", "fixed", "fading", "fading_lock_end0", "fading_robust")


class Replay:
    def __init__(self):
        grids, originals, self.polygons, _, self.daily, self.monthly, self.sources = inputs()
        self.geometry = {r: {face: restrict(grids[face], self.polygons[face], r) for face in MINING_ORDER} for r in RADII}
        self.events = {}
        inventory = []
        for face in MINING_ORDER:
            g100, g250 = [self.geometry[r][face] for r in RADII]
            for edge100, edge250 in zip(g100["edges"], g250["edges"], strict=True):
                np.testing.assert_array_equal(edge100, edge250)
            assert not (g100["support"] & ~g250["support"]).any()
            narrow = mapped_events(originals[face], g100)
            broad = mapped_events(originals[face], g250)
            common = narrow.loc[narrow["in_map"]].copy()
            matched = broad.set_index("event_id").loc[common["event_id"]]
            assert matched["in_map"].all() and np.array_equal(matched["cell"], common["cell"])
            self.events[face] = common
            inventory.append({"face":face, "cells_100":int(g100["support"].sum()),
                              "cells_250":int(g250["support"].sum()), "common_all":len(common),
                              **{f"common_{t}":len(eligible_events(common,t)) for t in THRESHOLDS},
                              **{f"wide_only_{t}":len(eligible_events(broad,t))-len(eligible_events(common,t)) for t in THRESHOLDS}})
        self.inventory = pd.DataFrame(inventory)
        assert all(self.events[d]["day"].max() < self.events[r]["day"].min()
                   for d,r in zip(MINING_ORDER, MINING_ORDER[1:]))

    @lru_cache(maxsize=8)
    def history_rows(self, face):
        table = eligible_events(self.events[face], "cd")
        return table["day"].to_numpy(dtype="datetime64[D]"), table["cell"].to_numpy()

    @lru_cache(maxsize=2500)
    def state(self, face, radius, day):
        times, cells = self.history_rows(face)
        result = local_history(day, times, cells, self.geometry[radius][face])
        cutoff = np.datetime64(day, "D") - np.timedelta64(2, "D")
        assert result[0] == int((times <= cutoff).sum())
        return result

    @lru_cache(maxsize=60)
    def historical_calendar(self, face, release_scheme):
        elapsed, excluded = RELEASES[release_scheme]
        source = self.monthly.loc[self.monthly["face"].eq(face)].sort_values("month").copy()
        end = pd.to_datetime(source["month"]).dt.to_period("M").dt.end_time.dt.normalize()
        source = source.assign(month_end=end, release_day=end + pd.Timedelta(days=elapsed))
        return source.loc[~source["month_end"].dt.month.isin(excluded)].set_index("release_day")

    @lru_cache(maxsize=4300)
    def base(self, face, radius, family, scheme, day):
        g = self.geometry[radius][face]
        support = g["support"]
        if family == "static":
            return g["log_base"][support], "static", pd.NaT, pd.NaT, np.nan
        if face == "6306":
            # All timing sensitivities refer to the earlier CAD maps. The archived receiver front is common.
            result = self.receiver_front(radius).get(day)
            return result
        cutoff = day - pd.Timedelta(days=2)
        calendar = self.historical_calendar(face, scheme)
        j = int(calendar.index.searchsorted(cutoff, side="right")) - 1
        if j < 0:
            advance, low, _, high = self.polygons[face].bounds
            status, month_end, released = "design_cut", pd.NaT, pd.NaT
        else:
            row = calendar.iloc[j]
            advance, low, high = row[["front_high_u_m", "lane_low_v_m", "lane_high_v_m"]]
            status, month_end, released = "cad_month", row["month_end"], row.name
            assert month_end <= released <= cutoff
        return (self.offset_front(face, radius, float(advance), float(low), float(high)),
                status, month_end, released, float(advance))

    @lru_cache(maxsize=160)
    def offset_front(self, face, radius, advance, low, high):
        g = self.geometry[radius][face]
        support = g["support"]
        factor = front_factors(g, advance, advance, low, high)[0][support]
        return g["log_base"][support] + np.log(factor)

    @lru_cache(maxsize=2)
    def receiver_front(self, radius):
        g = self.geometry[radius]["6306"]
        all_cd = eligible_events(self.events["6306"], "cd")
        found = {}
        for day, _, adjusted, _ in contexts("6306", g, all_cd, self.monthly, self.daily, "lagged_front"):
            row = self.daily.loc[day]
            cutoff = day - pd.Timedelta(days=2)
            assert row["position_asof_day"] <= cutoff and row["production_asof_day"] <= cutoff
            found[day] = (adjusted, "daily", pd.NaT, row["position_asof_day"], float(row["face_u_m_d2"]))
        return found

    @lru_cache(maxsize=24)
    def transfer(self, face, donors, radius, threshold):
        geometry = self.geometry[radius]
        fit = fit_offset(donors, threshold, geometry, self.events)
        return ratio(geometry[face], fit)

    def evaluate(self, face, donors, radius, threshold, family, timing, candidates, full):
        active = self.geometry[radius][face]["support_index"]
        donor_ratio = self.transfer(face, donors, radius, threshold)
        target = eligible_events(self.events[face], threshold)
        result = []
        for day, part in target.groupby("day", sort=True):
            base = self.base(face, radius, family, timing, day)
            if base is None:
                continue
            field, status, boundary, released, advance = base
            previous, recent, kernel = self.state(face, radius, day)
            cells = active[part["cell"].to_numpy()]
            case = part[["event_id", "day", "energy_j"]].assign(
                prior_cd=previous, recent_cd=recent, stage=class_stage(previous),
                front_source=status, month_end=boundary, release_day=released, front_u_m=advance,
            )
            for policy, alpha, half in candidates:
                pmf, weight = mass_for(field, donor_ratio, kernel, previous, recent, alpha, half)
                metrics = {}
                if full:
                    np.testing.assert_allclose(pmf.sum(), 1, rtol=0, atol=1e-12)
                    metrics = {"hit05":_top_hits(pmf, cells, 0.05), "hit20":_top_hits(pmf, cells, 0.20)}
                result.append(case.assign(policy=policy, alpha=alpha, half=half, effective_alpha=weight,
                                          nll=-np.log(pmf[cells]), **metrics))
        return pd.concat(result, ignore_index=True).assign(
            face=face, donors=",".join(donors), buffer_m=radius, threshold=threshold, family=family, timing=timing)


def tune(earlier, receiver):
    """Choose once on 100 m, first equalizing supported stages within each earlier face."""
    assert earlier["buffer_m"].eq(100).all()
    assert all(MINING_ORDER.index(f) < MINING_ORDER.index(receiver) for f in earlier["face"].unique())
    key = ["threshold", "family", "timing", "policy", "alpha", "half"]
    pooled = earlier.groupby(["face", "stage", *key], as_index=False).agg(nll=("nll","mean"), n=("nll","size"))
    kept = pooled.loc[pooled["n"].ge(3)]
    mean = kept.groupby(["face", *key], as_index=False)["nll"].mean().groupby(key, as_index=False)["nll"].mean()
    best = mean.sort_values(["nll", "alpha", "half"]).drop_duplicates(key[:4])
    choices = {(r.threshold, r.family, r.timing, r.policy):(r.alpha, r.half) for r in best.itertuples()}
    front = mean.loc[mean["family"].eq("lagged_front")]
    baseline = front.loc[front["policy"].eq("baseline"), ["threshold", "timing", "nll"]].rename(columns={"nll":"baseline_nll"})
    relative = front.loc[front["policy"].eq("fading")].merge(baseline, on=["threshold","timing"], validate="many_to_one")
    relative["diff"] = relative["nll"] - relative["baseline_nll"]
    robust = relative.groupby(["threshold","alpha","half"], as_index=False).agg(worst=("diff","max"), mean=("diff","mean"))
    robust = robust.sort_values(["worst","mean","alpha","half"]).drop_duplicates("threshold")
    return choices, {r.threshold:(r.alpha,r.half) for r in robust.itertuples()}, best, robust


def selected_grid(timing, family, threshold, choices, robust):
    if choices is None:
        weights = {"baseline":(0.,0), "fixed":(.5,0), "fading":(.5,20)}
    else:
        weights = {p:choices[(threshold,family,timing,p)] for p in POLICIES[:3]}
    if family == "lagged_front":
        weights["fading_lock_end0"] = weights["fading"] if choices is None else choices[(threshold,family,"end0","fading")]
        weights["fading_robust"] = weights["fading"] if robust is None else robust[threshold]
    return [(p, *value) for p,value in weights.items()]


def comparisons(result):
    match_key = ["face","family","timing","threshold","event_id","policy"]
    numeric = ["prior_cd","recent_cd","stage","alpha","half","front_source","front_u_m"]
    left = result.loc[result["buffer_m"].eq(100), match_key+numeric+ ["delta","day","hit20"]]
    right = result.loc[result["buffer_m"].eq(250), match_key+numeric+["delta","hit20"]]
    paired = left.merge(right, on=match_key, how="outer", indicator=True, suffixes=("_100","_250"), validate="one_to_one")
    assert paired["_merge"].eq("both").all()
    for key in numeric:
        pd.testing.assert_series_equal(paired[f"{key}_100"],paired[f"{key}_250"],check_names=False)
    paired["change_from_wider_support"] = paired["delta_250"] - paired["delta_100"]
    paired = paired.rename(columns={"stage_100":"stage"})
    subsets = [paired, paired.assign(stage="all"), paired.loc[paired["prior_cd_100"].lt(10)].assign(stage="0_to_9")]
    rows = []
    cols = ["face","family","timing","threshold","policy","stage"]
    for keys, group in pd.concat(subsets, ignore_index=True).groupby(cols):
        if keys[-2] == "baseline":
            continue
        span = _paired_14day_interval(group.reset_index(drop=True),group["day"].min(),group["change_from_wider_support"].reset_index(drop=True))
        rows.append(dict(zip(cols, keys), events=len(group), delta100=group["delta_100"].mean(),
                         delta250=group["delta_250"].mean(), support_change_delta=group["change_from_wider_support"].mean(),
                         change_lo=span[0] if span else np.nan, change_hi=span[1] if span else np.nan))
    return paired, pd.DataFrame(rows)


def summarize(result, daily):
    current = result.loc[result["face"].eq("6306")]
    parts = [result, result.assign(stage="all"), result.loc[result["prior_cd"].lt(10)].assign(stage="0_to_9"),
             current.loc[current["day"].isin(daily.index[daily["in_primary_scope"]])].assign(stage="initial_400")]
    rows = []
    cols = ["face","buffer_m","threshold","family","timing","stage","policy"]
    for keys, frame in pd.concat(parts,ignore_index=True).groupby(cols):
        if keys[-1] == "baseline":
            continue
        data = frame.reset_index(drop=True)
        interval = _paired_14day_interval(data, data["day"].min(), data["delta"])
        rows.append(dict(zip(cols,keys), events=len(data), days=data["day"].nunique(), nll=data["nll"].mean(),
                         reference_nll=data["reference_nll"].mean(), delta=data["delta"].mean(),
                         lo=interval[0] if interval else np.nan, hi=interval[1] if interval else np.nan,
                         alpha=data["alpha"].iloc[0], half=data["half"].iloc[0], effective_alpha=data["effective_alpha"].mean(),
                         hit20=data["hit20"].sum(), reference_hit20=data["reference_hit20"].sum()))
    return pd.DataFrame(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    replay = Replay()
    tune_pool, scored, chosen = [], [], []
    for ix, receiver in enumerate(RECIPIENTS, 1):
        donors = MINING_ORDER[:ix]
        choices, robust = None, None
        if tune_pool:
            choices, robust, table, robust_table = tune(pd.concat(tune_pool, ignore_index=True), receiver)
            table.to_csv(out / f"tuned_for_{receiver}.csv", index=False)
            robust_table.to_csv(out / f"robust_for_{receiver}.csv", index=False)
        for family, timing in SCENARIOS:
            for threshold in THRESHOLDS:
                selected = selected_grid(timing, family, threshold, choices,robust)
                chosen.extend({"face":receiver,"family":family,"timing":timing,"threshold":threshold,"policy":p,
                               "alpha":a,"half":h,"donors":",".join(donors)} for p,a,h in selected)
                for radius in RADII:
                    scored.append(replay.evaluate(receiver,donors,radius,threshold,family,timing,selected,full=True))
                if receiver != "6306":
                    tune_pool.append(replay.evaluate(receiver,donors,100,threshold,family,timing,GRID,full=False))
            print(f"{receiver} {timing} finished", flush=True)
    pd.DataFrame(chosen).to_csv(out/"frozen_choices.csv",index=False)
    result = pd.concat(scored, ignore_index=True)
    columns = ["face","buffer_m","family","timing","threshold","event_id"]
    assert not result.duplicated(columns + ["policy"]).any()
    baseline = result.loc[result["policy"].eq("baseline"), columns+["nll","hit20"]].rename(
        columns={"nll":"reference_nll","hit20":"reference_hit20"})
    result = result.merge(baseline,on=columns,validate="many_to_one")
    result["delta"] = result["nll"] - result["reference_nll"]
    assert result.loc[result["alpha"].eq(0),"delta"].eq(0).all()
    final = result.query("face == '6306' and policy == 'baseline' and family == 'lagged_front'")
    keys = ["buffer_m", "threshold", "event_id"]
    assert final.groupby(keys)["timing"].size().eq(len(RELEASES)).all()
    assert final.groupby(keys)["reference_nll"].nunique().eq(1).all()
    dated = result.loc[result["front_source"].eq("cad_month")]
    assert dated["release_day"].le(dated["day"]-pd.Timedelta(days=2)).all()
    assert dated["month_end"].le(dated["release_day"]).all()
    result.to_csv(out/"event_scores.csv",index=False,encoding="utf-8-sig")
    paired, summary = comparisons(result)
    summary.to_csv(out/"matched_support_sensitivity.csv",index=False)
    summarize(result,replay.daily).to_csv(out/"summary.csv",index=False)
    replay.inventory.to_csv(out/"common_eligibility.csv",index=False)
    baseline_events = result.query("buffer_m == 100 and threshold == 'cd' and policy == 'baseline' and family == 'lagged_front'").copy()
    baseline_events["front_age_days"] = (baseline_events["day"]-baseline_events["month_end"]).dt.days
    base_stats = baseline_events.groupby(["face","timing","front_source"],as_index=False).agg(
        count=("event_id","size"), median_age_days=("front_age_days","median"), nll=("nll","mean"))
    base_stats.to_csv(out/"front_assumption_exposure.csv",index=False)
    _write(out/"protocol.json", {"cutoff_days":2,"unit":"log probability mass at a 5 m XY cell, conditional on a recorded threshold event",
        "event_eligibility":"all training donor events, evaluation recipient events, phase anchor and local-KDE history use their respective common 100 m support; maps vary 100 versus 250 m on identical axes",
        "front_scenarios":"historical end dates have unconfirmed publication timestamps; add fixed hypothetical 0/14/30 days, omit quarter-end months, or only design cut. 6306 dated front is held fixed under all five assumptions",
        "policy":"earlier completed recipient faces only; stage-equal then face-equal at 100 m, carry exactly the same alpha and half-life into 250 m; minimax improvement for robust fading across five CAD timing scenarios",
        "source":"6306 strict overlap excludes unavailable dated fronts; source history timestamps represent event time, not proven archive release time",
        "paired_rows":len(paired),"time_ordered_cad_rows":len(dated),"source6306":replay.sources,
        "runner_sha256":_sha(Path(__file__)),"previous_input_script_sha256":_sha(SOURCE / "run_adaptive_transfer.py")})
    _write(out/"verified_outputs.json", {file.name:_sha(file) for file in sorted(out.iterdir()) if file.is_file()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    with threadpool_limits(limits=1):
        run(options.out.resolve())
