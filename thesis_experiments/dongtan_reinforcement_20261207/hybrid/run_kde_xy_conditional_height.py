"""Use a frozen 59-day KDE marginal to test independent conditional-height information."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEEP = ROOT / "dongtan_deep_experiments_20261205/cross_view"
CORE = ROOT / "dongtan_mainline_review_20261205/core"
BASELINES = ROOT / "dongtan_astra_review_20261205/baselines"
sys.path[:0] = [str(DEEP), str(CORE)]
from evaluate_factorial import field_scores
from paired_effects import paired_interval
from run_causal_fusion import CACHE, FLOOR, load, marginal_residual, memory

ARMS = (
    ("base_constant", "frozen_base", "constant"),
    ("base_local", "frozen_base", "local"),
    ("corrected_constant", "frozen_corrected", "constant"),
    ("corrected_local", "frozen_corrected", "local"),
)
WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0)
EXPECTED = {"validation": 36, "evaluation": 139, "extension": 10}
KDE = "kde59"
THESIS = "thesis_corrected"
STRESS = "fixed_half_base_conditional"
PRIMARY = "selected_2022"
EXPECTED_FROZEN_INPUTS = (
    CACHE / "axes.npz",
    CACHE / "cohort.json",
    CORE / "caches/mass_front_only.npy",
    CORE / "caches/mass_front_only_receipt.json",
    ROOT / "chazhi_6306_new6/data/source/events_local.csv",
    ROOT / "chazhi_6306_new6/results/6306_frozen_temporal_extension_v1/extension_events_local.csv",
    ROOT / "chazhi_6306_new6/results/dongtan_engineering_prior_v3/temporal_forecasts.csv",
    ROOT / "chazhi_6306_new6/results/6306_frozen_temporal_extension_v1/daily_forecasts.csv",
    DEEP / "run_causal_fusion.py",
    CORE / "evaluate_factorial.py",
    DEEP / "paired_effects.py",
)


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def inputs_signature():
    paths = (*EXPECTED_FROZEN_INPUTS, HERE / "评价方案.md", Path(__file__).resolve())
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


@dataclass
class Context:
    cases: list
    raw_fields: np.ndarray
    events: pd.DataFrame
    rates: pd.DataFrame
    edges: tuple
    volume: np.ndarray


def context():
    with np.load(CACHE / "axes.npz") as f:
        edges = tuple(f[f"{axis}_edges"] for axis in "zyx")
    dz, dy, dx = map(np.diff, edges)
    volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    cases = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    events, rates = load()
    # The thesis KDE explicitly reapplies the exact cache edges before the one-day forecast.
    for key, edge in zip(("z_m", "local_y_m", "local_x_m"), edges, strict=True):
        events = events.loc[events[key].ge(edge[0]) & events[key].lt(edge[-1])]
    raw_fields = np.load(CORE / "caches/mass_front_only.npy", mmap_mode="r")
    assert raw_fields.shape == (len(cases), *volume.shape)
    for split, count in EXPECTED.items():
        assert sum(len(c["events"]) for c in cases if c["split"] == split) == count
    return Context(cases, raw_fields, events, rates, edges, volume)


def predict_fields(c, i):
    case = c.cases[i]
    day = pd.Timestamp(case["date"])
    coords = tuple(np.asarray([e["cell"] for e in case["events"]], dtype=int).T)
    prior, n = memory(c.events, day, c.edges, c.volume, c.rates, (10_000, np.inf))
    q = np.maximum(c.raw_fields[i].astype(np.float64), FLOOR)
    q /= q.sum()
    mu = float(c.rates.at[day, "mu"])
    gate = mu / (mu + 0.35) if n else 0.0
    if gate:
        a, b, cc = marginal_residual(q, prior)
        corrected = q * np.exp((a + b + cc) / 3 * gate)
        corrected /= corrected.sum()
    else:
        corrected = q
    bxy = prior.sum(axis=0)
    area = np.diff(c.edges[1])[:, None] * np.diff(c.edges[2])[None, :]
    histogram_mass = np.maximum(bxy - 0.02 * area / area.sum(), 0.0) / 0.98
    local_support = n * histogram_mass * (2.0 * np.pi * 45.0 ** 2) / area
    return case, day, coords, prior, bxy, local_support, n, {
        "frozen_base": q, "frozen_corrected": corrected,
    }


def mix(p, bxy, donor, alpha):
    if np.ndim(alpha) == 0 and alpha == 0:
        return p
    transplanted = donor * (bxy / donor.sum(axis=0))[None]
    result = (1.0 - alpha) * p + alpha * transplanted
    np.testing.assert_allclose(result.sum(axis=0), bxy, rtol=1e-12, atol=1e-15)
    assert abs(result.sum() - 1) < 1e-10
    return result


def select(c, out, hashes):
    validation = []
    for i, row in enumerate(c.cases):
        if row["split"] != "validation":
            continue
        case, day, loc, p, bxy, support, _, donors = predict_fields(c, i)
        assert day.year == 2022
        xy = loc[1:]
        base = p[loc]
        volume = c.volume[loc]
        for arm, field, mode in ARMS:
            donor = donors[field]
            scaled = donor[loc] * bxy[xy] / donor.sum(axis=0)[xy]
            adaptive = 1.0 / (1.0 + support[xy]) if mode == "local" else 1.0
            for w in WEIGHTS:
                alpha = w * adaptive
                values = -np.log(((1 - alpha) * base + alpha * scaled) / volume)
                validation.extend(dict(arm=arm, max_alpha=w, day=case["date"],
                                       event_id=event["event_id"], nll=value)
                                  for event, value in zip(case["events"], values, strict=True))
    raw = pd.DataFrame(validation)
    grid = raw.groupby(["arm", "max_alpha"], as_index=False).agg(
        nll=("nll","mean"), count=("nll","size"))
    assert grid["count"].eq(EXPECTED["validation"]).all()
    order = {arm: i for i, (arm, *_args) in enumerate(ARMS)}
    grid["arm_order"] = grid.arm.map(order)
    grid = grid.sort_values(["nll", "max_alpha", "arm_order"]).reset_index(drop=True)
    choice = grid.drop_duplicates("arm").set_index("arm").max_alpha.to_dict()
    primary = str(grid.iloc[0].arm)
    raw.to_csv(out / "validation_event_scores.csv", index=False)
    grid.to_csv(out / "validation_grid.csv", index=False)
    issue = {
        "date": "2026-12-07",
        "selection": "2022 only, minimum mean C+D location NLL, ties lower weight then arm order",
        "primary": primary,
        "validation_event_count": EXPECTED["validation"],
        "maximum_weights": choice,
        "evaluation_design": {"counts": EXPECTED, "history_window_d": [2, 60],
                              "score_design": "Monthly and anchored 14-day paired block resampling",
                              "status": "retrospective; previously accessed evaluation timestamps"},
        "sha256": hashes,
    }
    (out / "selection.json").write_text(json.dumps(issue, indent=2, ensure_ascii=False), encoding="utf-8")
    print("2022 selection frozen:", primary, choice, flush=True)
    return issue


def score(c, out, issue):
    rows = []
    for i, row in enumerate(c.cases):
        if row["split"] == "validation":
            continue
        case, day, loc, p, bxy, support, n, donors = predict_fields(c, i)
        if not rows:
            cut = c.events.loc[c.events.day.le(day - pd.Timedelta(days=2))]
            recalc, n_recalc = memory(cut, day, c.edges, c.volume, c.rates, (10_000, np.inf))
            np.testing.assert_array_equal(p, recalc)
            assert n == n_recalc
        xy = loc[1:]
        event = pd.DataFrame(case["events"]).drop(columns=["cell", "position_zyx"]).assign(
            split=case["split"], day=day, n_history=n, kde_local_support=support[xy])
        pred = {KDE:(p, np.zeros_like(support)), THESIS:(donors["frozen_corrected"], np.full_like(support,np.nan))}
        for arm, field, mode in ARMS:
            w = issue["maximum_weights"][arm]
            alpha = w / (1 + support) if mode=="local" else np.full_like(support,w)
            pred[arm] = (mix(p,bxy,donors[field],alpha) if w else p), alpha
        half = np.full_like(support,0.5)
        pred[STRESS] = mix(p,bxy,donors["frozen_base"],half), half
        computed = {}
        for label,(field,alpha) in pred.items():
            if field is p and KDE in computed:
                values = computed[KDE]
            else:
                values = field_scores(field,loc,c.volume,c.edges)
            computed[label]=values
            if label != THESIS:
                np.testing.assert_allclose(values["xy_nll"], computed[KDE]["xy_nll"], rtol=0, atol=1e-11)
                np.testing.assert_allclose(
                    values["xyz_nll"] - computed[KDE]["xyz_nll"],
                    values["z_given_xy_nll"] - computed[KDE]["z_given_xy_nll"], rtol=0, atol=1e-11)
            frame = event.assign(arm=label, weight_at_event=alpha[xy], **values)
            rows.append(frame)
            if label==issue["primary"]:
                rows.append(frame.assign(arm=PRIMARY))
    result = pd.concat(rows, ignore_index=True)
    replay_check = verify_archive(result)
    result.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    report(result, out)
    (out / "verified_replay.json").write_text(json.dumps(replay_check, indent=2), encoding="utf-8")


def verify_archive(result):
    previous = pd.read_csv(BASELINES / "event_comparison.csv").query("model == 'recent_only'").set_index("event_id")
    network = pd.read_csv(CORE / "results/event_scores.csv").query("arm == 'front_only/rate_legacy'").set_index("event_id")
    type_map = {KDE:(previous,"nll"), THESIS:(network,"xyz_nll")}
    for arm,(old,key) in type_map.items():
        curr = result.loc[result.arm.eq(arm)].set_index("event_id").sort_index()
        old = old.sort_index()
        assert curr.index.equals(old.index)
        np.testing.assert_allclose(curr.xyz_nll, old[key], rtol=0, atol=1e-7)
        for budget in [1, 5]:
            np.testing.assert_array_equal(curr[f"hit{budget}"].astype(bool), old[f"hit{budget}"].astype(bool))
    assert not result.duplicated(["arm", "split", "event_id"]).any()
    return {"archived_events_matched": len(previous), "kde_nll_and_hits": True,
            "thesis_nll_and_hits": True, "xy_marginal_fixed": True,
            "all_fields_normalized": True, "future_perturbation": True,
            "splits": {s: int(len(result.loc[result.arm.eq(KDE)&result.split.eq(s)]))
                       for s in ("evaluation","extension")}}


def block_interval(day, delta, split):
    start = pd.Timestamp({"evaluation":"2023-01-01","extension":"2024-01-19"}[split])
    block = (day - start).dt.days // 14
    grouped = pd.DataFrame({"block":block, "delta":delta}).groupby("block")["delta"].agg(["sum","size"])
    if len(grouped)<2:
        return (np.nan,np.nan)
    draw = np.random.default_rng(41221).integers(len(grouped),size=(4000,len(grouped)))
    return np.quantile(grouped["sum"].to_numpy()[draw].sum(axis=1) /
                       grouped["size"].to_numpy()[draw].sum(axis=1), [0.025, 0.975])


def report(result,out):
    append = result.loc[result.band.eq(3)].assign(group="D")
    grouped = pd.concat([result.assign(group="C+D"),append])
    stats = grouped.groupby(["split","group","arm"],as_index=False).agg(
        n=("event_id","size"), xyz_nll=("xyz_nll","mean"), xy_nll=("xy_nll","mean"),
        z_nll=("z_given_xy_nll","mean"), hit1=("hit1","sum"), hit5=("hit5","sum"),
        mean_weight=("weight_at_event","mean"))
    stats.to_csv(out / "summary.csv",index=False)
    contrasts = []
    for (split,group), pairs in grouped.groupby(["split","group"]):
        ref = pairs.loc[pairs.arm.eq(KDE)].set_index("event_id").sort_index()
        for name,arm in pairs.groupby("arm"):
            if name==KDE:
                continue
            sample=arm.set_index("event_id").sort_index()
            assert sample.index.equals(ref.index)
            delta = sample.xyz_nll - ref.xyz_nll
            lo,hi = paired_interval(sample.day, delta)
            blo,bhi=block_interval(sample.day,delta,split)
            details = {}
            for k in (1,5):
                base_hit=ref[f"hit{k}"].astype(bool)
                new_hit=sample[f"hit{k}"].astype(bool)
                d=new_hit.astype(int)-base_hit.astype(int)
                l,h=paired_interval(sample.day,d)
                details.update({f"hit{k}_gain":int((d>0).sum()), f"hit{k}_loss":int((d<0).sum()),
                                f"hit{k}_rate_delta":float(d.mean()), f"hit{k}_lo":l,f"hit{k}_hi":h})
            contrasts.append(dict(split=split,group=group,arm=name,n=len(delta),nll_delta=delta.mean(),
                                  month_lo=lo,month_hi=hi,day14_lo=blo,day14_hi=bhi,**details))
    table=pd.DataFrame(contrasts)
    table.to_csv(out / "paired.csv",index=False)
    print(stats.query("group=='C+D'").to_string(index=False), flush=True)
    print(table.query("arm in ['selected_2022','thesis_corrected']").to_string(index=False), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=("select","score","both"),default="both")
    options=parser.parse_args()
    out=options.out.resolve()
    assert out.is_relative_to(HERE), out
    hashes = inputs_signature()
    if options.phase in ("both","select"):
        out.mkdir(parents=True,exist_ok=False)
        issue = select(context(),out,hashes)
    else:
        issue=json.loads((out / "selection.json").read_text(encoding="utf-8"))
        assert issue["sha256"] == hashes, "Script or inputs changed since validation"
    if options.phase in ("both","score"):
        score(context(),out,issue)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

