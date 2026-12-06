"""Stress-test the frozen front-only model when the documented front arrives later."""

import argparse
from bisect import bisect_right
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MAIN=ROOT/"dongtan_mainline_review_20261205"
DEEP=ROOT/"dongtan_deep_experiments_20261205"
sys.path[:0]=[str(MAIN/"core"),str(DEEP/"cross_view")]
from cache_factorial import MinimalModel, ablation, strict
from evaluate_factorial import volume_hits
from paired_effects import paired_interval
from run_causal_fusion import CACHE, FLOOR, load, marginal_residual, mass_change, memory


POLICIES={"ref_D2":(2,0),"delay1_D3":(3,0),"delay3_D5":(5,0),"delay7_D9":(9,0),"delay3_D5_with_carry":(5,7)}


def report_asof(production, usable, nominal, carry):
    source=production.get(nominal,{})
    if source.get("chainage_valid") == "1":
        return source,nominal
    if carry:
        index=bisect_right(usable,nominal)-1
        if index>=0:
            day=usable[index]
            if (pd.Timestamp(nominal)-pd.Timestamp(day)).days<=carry:
                return production[day],day
    return {},None


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    device=torch.device("cuda:0")
    ctx,_=ablation.encoder.make_context()
    cohorts=ablation.cases_with_extension(ctx)
    axes=tuple(getattr(ctx["geo"],f"{a}_edges") for a in "zyx")
    dz,dy,dx=map(np.diff,axes)
    volume=dz[:,None,None]*dy[None,:,None]*dx[None,None,:]
    archive=json.loads((CACHE/"cohort.json").read_text(encoding="utf-8"))
    assert len(cohorts)==len(archive)
    registered=ctx["production"].copy()
    available=sorted(day for day,row in registered.items() if row.get("chainage_valid")=="1")
    model_path=MAIN/"core/caches"
    checkpoint_protocol=strict.sha(model_path/"protocol.json")
    ensemble=[]
    for seed in strict.SEEDS:
        path=model_path/"checkpoints"/f"front_only_seed{seed}.pt"
        cp=torch.load(path,map_location="cpu",weights_only=True)
        assert cp["protocol_sha256"]==checkpoint_protocol
        model=MinimalModel("front_only",seed)
        model.load_state_dict(cp["model"])
        ensemble.append(model.to(device).eval())
    ids={str(d):index for index,d in enumerate(ctx["xy"].days)}
    base=np.load(model_path/"mass_front_only.npy",mmap_mode="r")
    static=strict.static(ctx,device)
    history,rates=load()
    rows=[]
    for idx,case in enumerate(archive):
        split=case["split"]
        if split=="validation":
            continue
        day=case["date"]
        target_day=pd.Timestamp(day)
        cohort=pd.DataFrame(case["events"])
        coords=tuple(np.asarray(cohort["cell"].tolist()).T)
        ref_day=str((target_day-pd.Timedelta(days=2)).date())
        report=registered.get(ref_day,{})
        state="missing_advance" if report.get("advance_valid")!="1" else ("positive" if float(report["advance_m"])>0 else "zero")
        h,n=memory(history,target_day,axes,volume,rates,(10_000,np.inf))
        mu=float(rates.at[target_day,"mu"])
        rate_gate=mu/(mu+0.35) if n else 0.0
        memo={}
        for method,(lag,carry) in POLICIES.items():
            nominal=str((target_day-pd.Timedelta(days=lag)).date())
            archive_row,source_day=report_asof(registered,available,nominal,carry)
            assert source_day is None or source_day<=nominal<=ref_day
            original=registered.get(ref_day,{})
            g0=float(original["cumulative_m"]) if original.get("chainage_valid")=="1" else np.nan
            ga=float(archive_row["cumulative_m"]) if source_day is not None else np.nan
            if method=="ref_D2" or (np.isfinite(g0) and ga==g0) or (np.isnan(g0) and np.isnan(ga)):
                raw=base[idx]
            elif ga in memo:
                raw=memo[ga]
            else:
                # The model still receives the original recent event maps. Replace only the D−2 report.
                ctx["production"][ref_day]=archive_row
                raw=ablation.encoder.predict_mass(ensemble,ctx,ids[day],static,device).cpu().numpy()
                ctx["production"][ref_day]=original
                memo[ga]=raw
            q=np.maximum(raw.astype(np.float64),FLOOR)
            q/=q.sum()
            correction=mass_change(q,sum(marginal_residual(q,h))/3,rate_gate,"all_views")
            for recipe,p in (("raw",q),("fixed_gate",correction)):
                rows.append(cohort[["event_id","band"]].assign(day=target_day,split=split,method=method,
                          recipe=recipe,state_D2=state,report_asof=source_day,front_diff_m=ga-g0,
                          nll=-np.log(p[coords]/volume[coords]),**volume_hits(p,volume,coords)))
        if idx%25==0:
            print(f"{idx} / {len(archive)}",flush=True)
    scores=pd.concat(rows,ignore_index=True)
    baseline=pd.read_csv(MAIN/"core/results/event_scores.csv").query("base == 'front_only'")
    for recipe,old in (("raw","base"),("fixed_gate","rate_legacy")):
        check=scores.query("method == 'ref_D2' and recipe == @recipe").set_index("event_id")
        target=baseline.query("scheme == @old").set_index("event_id").loc[check.index]
        np.testing.assert_allclose(check["nll"],target["xyz_nll"],atol=1e-6,rtol=0)
        np.testing.assert_array_equal(check[["hit1","hit5"]],target[["hit1","hit5"]])
    joined=scores.merge(scores.query("method == 'ref_D2'")[["event_id","recipe","nll"]].rename(columns={"nll":"reference_nll"}),
                        on=["event_id","recipe"],validate="many_to_one")
    tab=[]
    slices=pd.concat([joined.assign(group="all"),joined.assign(group=joined["state_D2"]),
                     joined.loc[joined["band"].eq(3)].assign(group="D")])
    for keys,subset in slices.groupby(["split","group","method","recipe"]):
        diff=subset["nll"]-subset["reference_nll"]
        lo,hi=paired_interval(subset["day"],diff)
        tab.append(dict(zip(["split","group","method","recipe"],keys),events=len(subset),
                       invalid_reports=int(subset["report_asof"].isna().sum()),mean_nll=subset["nll"].mean(),
                       delta_D2=diff.mean(),ci_lo=lo,ci_hi=hi,hit1=subset["hit1"].sum(),hit5=subset["hit5"].sum()))
    scores.to_csv(out/"event_scores.csv",index=False)
    pd.DataFrame(tab).to_csv(out/"summary.csv",index=False)
    (out/"audit.json").write_text(json.dumps({"same_original_model":True,"same_event_history_D_minus_2":True,
        "only_front_availability_changed":True,"original_D2_scores_reproduced":True,"tested":POLICIES},indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with threadpool_limits(limits=1):
        run(args.out.resolve())
