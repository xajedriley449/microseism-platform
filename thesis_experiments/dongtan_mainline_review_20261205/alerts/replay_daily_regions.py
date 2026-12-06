"""Evaluate at-least-one-event risk on identical spatial regions for all forecast days."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "dongtan_deep_experiments_20261205/cross_view"), str(HERE.parent / "core")]
from cache_factorial import ablation
from paired_effects import paired_interval
from run_causal_fusion import CACHE, FLOOR, load, marginal_residual, mass_change, memory


def risk_regions(mass, volume, cap):
    density = mass.ravel()/volume
    indices = np.argpartition(-density, cap - 1)[:cap]
    minimum = density[indices].min()
    # Recover stable grid order if the partial sort slices through an exact tie.
    higher = indices[density[indices] > minimum]
    if len(higher) < cap:
        all_ties = np.flatnonzero(density == minimum)
        indices = np.r_[higher, all_ties[:cap-len(higher)]]
    ordered = indices[np.lexsort((indices,-density[indices]))]
    cumulative = np.cumsum(volume[ordered])
    return {k:ordered[:np.searchsorted(cumulative, volume.sum() * k / 100, side="right")] for k in (1,5)}


def summarize(daily):
    rows = []
    for (split, owner, budget), group in daily.groupby(["split","region","budget"]):
        a = group.query("model == 'baseline'").sort_values("day").set_index("day")
        b = group.query("model == 'corrected'").sort_values("day").set_index("day")
        np.testing.assert_array_equal(a["observed"],b["observed"])
        assert a.index.equals(b.index)
        for metric in ("brier","log_loss"):
            delta = b[metric]-a[metric]
            lo,hi = paired_interval(pd.Series(a.index,index=a.index),delta)
            rows.append({"split":split,"region":owner,"budget":budget,"days":len(a),
                "active_region_days":int(a["observed"].sum()),"reference_expected_days":a["probability"].sum(),
                "corrected_expected_days":b["probability"].sum(),"metric":metric,"baseline":a[metric].mean(),
                "corrected":b[metric].mean(),"delta":delta.mean(),"ci_low":lo,"ci_high":hi})
    return pd.DataFrame(rows)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    device = torch.device("cuda:0")
    context,_ = ablation.encoder.make_context()
    cohort = ablation.cases_with_extension(context)
    grid = context["geo"]
    axes = grid.z_edges,grid.y_edges,grid.x_edges
    dz,dy,dx = map(np.diff,axes)
    volume = dz[:,None,None]*dy[None,:,None]*dx[None,None,:]
    flat_volume = volume.ravel()
    cap = min(volume.size, math.ceil(volume.sum()*0.05/flat_volume.min())+1)
    ids = {str(d):i for i,d in enumerate(context["xy"].days)}
    static = ablation.strict.static(context,device)
    models = ablation.encoder.load_ensemble("convgru",device)
    history,rates = load()
    forecasts = rates.loc[rates["split"].isin(["evaluation","extension"])]
    assert forecasts.groupby("split")["count"].agg(["size","sum"]).to_dict("index") == {
        "evaluation":{"size":383,"sum":139},"extension":{"size":93,"sum":10}}
    rows = []
    with torch.inference_mode():
        for i,(date,forecast) in enumerate(forecasts.iterrows(),1):
            day = str(date.date())
            case = cohort.get((forecast["split"], day),[])
            assert len(case) == forecast["count"]
            occupied = np.ravel_multi_index(np.array([item[2] for item in case]).T,volume.shape) if case else np.empty(0,dtype=int)
            raw = ablation.encoder.predict_mass(models,context,ids[day],static,device).cpu().numpy()
            q = np.maximum(raw.astype(np.float64),FLOOR)
            q /= q.sum()
            h,n = memory(history,date,axes,volume,rates,(10_000,np.inf))
            mu = float(forecast["mu"])
            gate = mu/(mu+0.35) if n else 0.0
            p = mass_change(q,sum(marginal_residual(q,h))/3,gate,"all_views")
            fields = {"baseline":q,"corrected":p}
            for owner, mass in fields.items():
                for budget,cells in risk_regions(mass,flat_volume,cap).items():
                    hits = int(np.isin(occupied,cells).sum())
                    for model, predicted in fields.items():
                        enclosed = predicted.ravel()[cells].sum()
                        risk = -np.expm1(-mu*enclosed)
                        ll = -np.log(risk) if hits else -np.log1p(-risk)
                        rows.append({"split":forecast["split"],"day":date,"region":owner,"budget":budget,
                            "model":model,"observed":bool(hits),"captured_events":hits,"conditional_mass":enclosed,
                            "count_mean":mu,"probability":risk,"brier":(risk-bool(hits))**2,"log_loss":ll})
            if i%60 == 0:
                print(f"{i} / {len(forecasts)}",flush=True)
    daily = pd.DataFrame(rows)
    own = daily.query("region == model").groupby(["split","model","budget"])["captured_events"].sum().sort_index()
    archived = pd.read_csv(ROOT / "dongtan_deep_experiments_20261205/cross_view/results/summary.csv")
    locked = archived.query("group == 'C+D' and arm in ['baseline','all_views_rate_gated']").copy()
    locked["model"] = locked["arm"].replace({"all_views_rate_gated":"corrected"})
    expected = locked.set_index(["split","model"])[["hit1","hit5"]].rename(columns={"hit1":1,"hit5":5}).stack().sort_index()
    np.testing.assert_array_equal(own,expected)
    daily.to_csv(out/"all_day_predictions.csv",index=False)
    summarize(daily).to_csv(out/"summary.csv",index=False)
    (out/"audit.json").write_text(json.dumps({"days":len(forecasts),"main_events":139,"extension_events":10,
        "fixed_region_comparisons":True,"region_event_hits_match_archive":True,
        "target":"at least one recorded C+D event inside the day's specified fixed-volume region",
        "poisson_assumption":"independent conditional spatial allocation with shared archived count mean"},indent=2),encoding="utf-8")


if __name__ == "__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,required=True)
    args=arg.parse_args()
    with threadpool_limits(limits=1):
        run(args.out.resolve())
