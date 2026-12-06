"""Replay the frozen front-only probability field and unchanged regional rate update."""
import json
import math
from pathlib import Path
import sys
import hashlib

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CORE = ROOT / "dongtan_mainline_review_20261205/core"
sys.path[:0] = [str(ROOT / "dongtan_mainline_review_20261205/alerts"), str(CORE),
                str(ROOT / "dongtan_validation_optimization_20261205/risk")]
from replay_daily_regions import ablation, load, memory, marginal_residual, mass_change, risk_regions
from cache_factorial import MinimalModel
from calibrate_region_risk import exact_target_domain, compute_metadata, gamma_count_policy
from paired_effects import paired_interval


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    ctx, _ = ablation.encoder.make_context()
    cases = ablation.cases_with_extension(ctx)
    static = ablation.strict.static(ctx, device)
    grid = ctx["geo"]
    edges = grid.z_edges, grid.y_edges, grid.x_edges
    dz, dy, dx = map(np.diff, edges)
    vol = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    cap = math.ceil(vol.sum() * 0.05 / vol.min()) + 1
    models = []
    checkpoints = CORE / "caches"
    digest = hashlib.sha256((checkpoints / "protocol.json").read_bytes()).hexdigest()
    for seed in (42, 43, 44):
        ck = torch.load(checkpoints / "checkpoints" / f"front_only_seed{seed}.pt", map_location="cpu", weights_only=True)
        assert ck["protocol_sha256"] == digest
        model = MinimalModel("front_only",seed)
        model.load_state_dict(ck["model"])
        models.append(model.eval().to(device))
    events,rates = load()
    scoped,_ = exact_target_domain(events,rates)
    known = compute_metadata(scoped,rates)
    updates = gamma_count_policy(known)
    ids = {str(d):i for i,d in enumerate(ctx["xy"].days)}
    scored, observed_scores = [], []
    for i,(date,row) in enumerate(rates[rates.split.isin(["evaluation","extension"])].iterrows(),1):
        day = str(date.date())
        records = cases.get((row.split,day),[])
        assert len(records) == row["count"]
        with torch.inference_mode():
            raw = ablation.encoder.predict_mass(models,ctx,ids[day],static,device).cpu().numpy()
        q = np.maximum(raw.astype("float64"),1e-300)
        q /= q.sum()
        h,n = memory(scoped,date,edges,vol,rates,(1e4,np.inf))
        gate = row.mu/(row.mu+0.35) if n else 0.0
        p = mass_change(q,sum(marginal_residual(q,h))/3,gate,"all_views")
        areas = risk_regions(p,vol.ravel(),cap)
        idx = [tuple(item[2]) for item in records]
        flat = [np.ravel_multi_index(cell,vol.shape) for cell in idx]
        for item, cell in zip(records,idx):
            observed_scores.append(dict(day=day, split=row.split, event_id=item[0][1],
                                        source_row=int(item[0][0]),
                                        xyz_nll=-np.log(p[cell]/vol[cell])))
        for budget,cells in areas.items():
            total = p.ravel()[cells].sum()
            hits = int(np.isin(flat,cells).sum())
            intensity = row.mu * total
            a,b = updates.loc[date,["alpha_operations","beta_operations"]]
            raw_prob = -np.expm1(-intensity)
            calibrated = -np.expm1(-a*np.log1p(intensity/b))
            scored.append(dict(day=date,split=row.split,budget=budget,mass=total,events=len(idx),hits=hits,
                               raw=raw_prob,gamma=calibrated))
        if i%80==0: print("replayed",i,flush=True)
    dd = pd.DataFrame(scored)
    ss = pd.DataFrame(observed_scores)
    ref = pd.read_csv(CORE/"results/event_scores.csv").query("arm=='front_only/rate_legacy'")
    expected = ref[ref.split.isin(["evaluation", "extension"])]
    keys = ["day", "split", "event_id", "source_row"]
    matched = ss.merge(expected[keys + ["xyz_nll"]],
                       on=keys, how="outer", validate="one_to_one",
                       suffixes=("_replayed", "_archive"), indicator=True)
    assert len(matched) == 149 and matched["_merge"].eq("both").all()
    np.testing.assert_allclose(matched.xyz_nll_replayed, matched.xyz_nll_archive, rtol=0, atol=3e-5)
    rows=[]
    for (split,budget), df in dd.groupby(["split","budget"]):
        y=df.hits.gt(0).astype(int)
        res=dict(split=split,budget=budget,days=len(df),observed_days=int(y.sum()),hits=int(df.hits.sum()))
        assert res["hits"]=={("evaluation",1):99,("evaluation",5):129,("extension",1):5,("extension",5):8}[(split,budget)]
        for metric in ("brier","logloss"):
            losses={}
            for model in ("raw","gamma"):
                prob=df[model].clip(1e-12,1-1e-12)
                losses[model]=(prob-y)**2 if metric=="brier" else -(y*np.log(prob)+(1-y)*np.log1p(-prob))
                res[f"{metric}_{model}"]=losses[model].mean()
            delta=losses["gamma"]-losses["raw"]
            res[f"{metric}_delta"]=delta.mean()
            res[f"{metric}_lo"],res[f"{metric}_hi"]=paired_interval(df.day,delta)
        rows.append(res)
    dd.to_csv(OUT/"simplified_region_days.csv",index=False)
    matched.drop(columns="_merge").to_csv(OUT/"replayed_event_identity.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT/"simplified_region_summary.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

