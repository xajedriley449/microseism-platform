"""Distinguish event rank skill from calibration of conditional map probabilities."""

import argparse
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "dongtan_deep_experiments_20261205/cross_view"))
from paired_effects import paired_interval
from run_causal_fusion import CACHE, FLOOR, load, marginal_residual, mass_change, memory


POWERS = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0)
QUANTILES = (0.5, 0.8, 0.9)
BUDGETS = (0.01, 0.05)


def calibrate(q, ordered, volume, flat_cells, power, full):
    base = np.log(q.ravel()) - np.log(volume)
    log_mass = power * base + np.log(volume)
    log_mass -= log_mass.max()
    p = np.exp(log_mass)
    p /= p.sum()
    out = {"nll":-np.log(p[flat_cells] / volume[flat_cells])}
    if not full:
        return out
    rank = np.empty(len(ordered), dtype=np.int32)
    rank[ordered] = np.arange(len(ordered))
    sorted_mass = np.cumsum(p[ordered])
    sorted_volume = np.cumsum(volume[ordered])
    for level in QUANTILES:
        size = np.searchsorted(sorted_mass, level)
        tag = f"p{round(level*100)}"
        out[f"hit_{tag}"] = rank[flat_cells] <= size
        out[f"volume_{tag}"] = sorted_volume[size] / sorted_volume[-1]
    for level in BUDGETS:
        size = np.searchsorted(sorted_volume, level * sorted_volume[-1], side="right")
        out[f"hit_v{round(level*100)}"] = rank[flat_cells] < size
        out[f"prob_v{round(level*100)}"] = sorted_mass[size - 1]
    return out


def run(cache_dir, out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(CACHE / "axes.npz") as f:
        axes = tuple(f[f"{a}_edges"] for a in "zyx")
    dz,dy,dx = map(np.diff, axes)
    volume = dz[:,None,None]*dy[None,:,None]*dx[None,None,:]
    cases = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    sources = {"full":np.load(CACHE / "mass_cache.npy", mmap_mode="r"),
               "no_production":np.load(cache_dir / "mass_no_production.npy", mmap_mode="r")}
    history,rates = load()
    tune, results, selected = [], [], None
    for i, case in enumerate(cases):
        split,day = case["split"],pd.Timestamp(case["date"])
        mapping = pd.DataFrame(case["events"])
        coords = np.ravel_multi_index(np.asarray(mapping["cell"].tolist()).T, volume.shape)
        memory_field, n = memory(history, day, axes, volume, rates, (10_000,np.inf))
        mu = float(rates.at[day,"mu"])
        if split != "validation" and selected is None:
            table = pd.DataFrame(tune).groupby(["model","power"],as_index=False).agg(mean_nll=("nll","mean"))
            table.to_csv(out/"validation_temperatures.csv",index=False)
            best = table.assign(displacement=abs(table["power"]-1)).sort_values(["mean_nll","displacement"])
            selected = best.drop_duplicates("model").set_index("model")["power"].to_dict()
            (out/"frozen_temperatures.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
        for origin,maps in sources.items():
            q = np.maximum(maps[i].astype(np.float64),FLOOR)
            q /= q.sum()
            ratio = sum(marginal_residual(q, memory_field))/3
            gate = mu/(mu+0.35) if n else 0
            for model,p in ((f"{origin}/raw",q),(f"{origin}/correction",mass_change(q,ratio,gate,"all_views"))):
                if split == "validation":
                    for w in POWERS:
                        losses = calibrate(p, None, volume.ravel(), coords, w, full=False)["nll"]
                        tune.extend({"model":model,"power":w,"nll":val} for val in losses)
                    continue
                order = np.argsort(-(p/volume).ravel(),kind="stable")
                for label,power in (("original",1.0),("temperature",selected[model])):
                    vals = calibrate(p,order,volume.ravel(),coords,power,full=True)
                    results.append(mapping[["event_id","band"]].assign(split=split,day=day,model=model,
                        mode=label,power=power,**vals))
    scores = pd.concat(results,ignore_index=True)
    assert not scores.duplicated(["event_id","model","mode"]).any()
    original = scores.query("mode == 'original'").set_index(["event_id","model"]).sort_index()
    updated = scores.query("mode == 'temperature'").set_index(["event_id","model"]).sort_index()
    np.testing.assert_array_equal(original[["hit_v1","hit_v5"]],updated[["hit_v1","hit_v5"]])
    scores.to_csv(out/"event_calibration.csv",index=False)
    summary=[]
    for (split, model, mode), part in scores.groupby(["split","model","mode"]):
        row = {"split":split,"model":model,"mode":mode,"power":part["power"].iloc[0],"events":len(part),"density_nll":part["nll"].mean()}
        for budget in (1,5):
            actual, predicted = part[f"hit_v{budget}"],part[f"prob_v{budget}"]
            row.update({f"v{budget}_hit_rate":actual.mean(),f"v{budget}_expected":predicted.mean(),f"v{budget}_brier":((actual-predicted)**2).mean()})
        for level in (50,80,90):
            row.update({f"p{level}_empirical_coverage":part[f"hit_p{level}"].mean(),f"p{level}_average_volume":part[f"volume_p{level}"].mean()})
        summary.append(row)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    pairs=[]
    for (split,model), part in scores.groupby(["split","model"]):
        pair = part.pivot(index=["day","event_id"],columns="mode",values="nll").reset_index()
        d=pair["temperature"]-pair["original"]
        lo,hi=paired_interval(pair["day"],d)
        pairs.append({"split":split,"model":model,"delta":d.mean(),"ci_low":lo,"ci_high":hi})
    pd.DataFrame(pairs).to_csv(out/"paired.csv",index=False)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--caches",type=Path,required=True)
    options=parser.parse_args()
    with threadpool_limits(limits=1):
        run(options.caches,options.out.resolve())
