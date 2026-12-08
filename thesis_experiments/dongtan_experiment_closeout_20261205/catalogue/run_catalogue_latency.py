"""Closeout stress test of delayed earthquake records while keeping the D−2 front fixed."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import gammaln, xlogy
from threadpoolctl import threadpool_limits
import torch


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MAIN=ROOT/"dongtan_mainline_review_20261205"
DEEP=ROOT/"dongtan_deep_experiments_20261205"
sys.path[:0]=[str(MAIN/"core"),str(DEEP/"cross_view")]
from cache_factorial import MinimalModel,ablation,strict
from evaluate_factorial import volume_hits
from paired_effects import paired_interval
from run_causal_fusion import CACHE,FLOOR,load,marginal_residual,mass_change,memory


STATES=((2,"dated"),(3,"dated"),(3,"shift"),(5,"dated"),(5,"shift"))
GATE_SCALE=(0.0,0.5,1.0,1.5)
RECIPES=("delay_tuned_gate","original_gate","raw")


def make_inputs(context,index,device,lag,layout):
    delta=lag-2

    def delayed_window(day):
        assert day>=10+delta
        return slice(day-10-delta,day-1-delta),day-2

    with patch.object(strict,"input_days",delayed_window):
        batch=strict.model_inputs(context,index,strict.VIEWS,device)
    used_days=list(range(index-10-delta,index-1-delta))
    assert len(used_days)==9 and max(used_days)==index-lag
    if layout=="dated" and delta:
        batch={name:(torch.cat([history[:,delta:],torch.zeros_like(history[:,:delta])],dim=1),condition)
               for name,(history,condition) in batch.items()}
        used_days=used_days[delta:]
        assert min(used_days)==index-10
    return batch,used_days


def predict(models,context,index,device,static,lag,layout):
    batch,used=make_inputs(context,index,device,lag,layout)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
        out=torch.stack([model(batch,static)[0].exp() for model in models]).mean(0).cpu().numpy()
    assert all(index-10-(lag-2)<=i<=index-lag for i in used)
    return out


def count_part(rates,scores):
    primary=rates.loc[rates["split"].isin(["evaluation","extension"])]
    rows=[]
    for lag in (2,3,5):
        earlier=primary.index-pd.Timedelta(days=lag-2)
        refs=rates.reindex(earlier)
        assert not refs["mu"].isna().any()
        assert (refs["asof_day"].to_numpy() <= (primary.index-pd.Timedelta(days=lag)).to_numpy()).all()
        mu=refs["mu"].to_numpy()
        outcome=primary["count"].to_numpy()
        if not (np.isfinite(mu) & (mu >= 0)).all():
            raise ValueError(f"Invalid Poisson intensity for catalogue lag {lag}")
        pc=primary.assign(pred_count=mu,count_nll=mu-xlogy(outcome,mu)+gammaln(outcome+1),
                          brier=(-np.expm1(-mu)-(outcome>0))**2)
        for split,day in pc.groupby("split"):
            for layout in ("dated","shift") if lag!=2 else ("dated",):
                part=scores.loc[scores["split"].eq(split)&scores["lag"].eq(lag)&scores["layout"].eq(layout)]
                for name in RECIPES:
                    group=part.loc[part["recipe"].eq(name)]
                    daily=group.groupby("day",dropna=False)["xyz_nll"]
                    counts=daily.size()
                    if (not counts.index.isin(day.index).all()
                            or not np.array_equal(counts.reindex(day.index,fill_value=0),day["count"])):
                        raise ValueError(f"Spatial cases do not match daily counts for {split}, lag {lag}, {layout}, {name}")
                    if not np.isfinite(group["xyz_nll"].to_numpy(dtype=float)).all():
                        raise ValueError(f"Invalid spatial NLL for {split}, lag {lag}, {layout}, {name}")
                    space=daily.sum().reindex(day.index,fill_value=0)
                    rows.append({"split":split,"lag":lag,"layout":layout,"recipe":name,"days":len(day),
                                 "count_nll":day["count_nll"].mean(),"brier":day["brier"].mean(),
                                 "conditional_density_nll_per_day":space.mean(),
                                 "joint_ordered_density_nll":(day["count_nll"]+space).mean()})
    return pd.DataFrame(rows)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    device=torch.device("cuda:0")
    context,_=ablation.encoder.make_context()
    cohort=ablation.cases_with_extension(context)
    geometry=context["geo"]
    axes=tuple(getattr(geometry,f"{x}_edges") for x in "zyx")
    dz,dy,dx=map(np.diff,axes)
    volume=dz[:,None,None]*dy[None,:,None]*dx[None,None,:]
    original=json.loads((CACHE/"cohort.json").read_text(encoding="utf-8"))
    assert len(original)==len(cohort)
    source=MAIN/"core/caches"
    identity=strict.sha(source/"protocol.json")
    ensemble=[]
    for seed in strict.SEEDS:
        cp=torch.load(source/"checkpoints"/f"front_only_seed{seed}.pt",map_location="cpu",weights_only=True)
        assert cp["protocol_sha256"]==identity
        model=MinimalModel("front_only",seed)
        model.load_state_dict(cp["model"])
        ensemble.append(model.to(device).eval())
    lookup={str(day):i for i,day in enumerate(context["xy"].days)}
    reference=np.load(source/"mass_front_only.npy",mmap_mode="r")
    static=strict.static(context,device)
    history,rates=load()
    tuning=[]
    scores=[]
    gates=None
    for index,current in enumerate(original):
        day=pd.Timestamp(current["date"])
        split=current["split"]
        iday=lookup[current["date"]]
        target=pd.DataFrame(current["events"])
        coords=tuple(np.asarray(target["cell"].tolist()).T)
        memories={}
        for lag in (2,3,5):
            old=day-pd.Timedelta(days=lag-2)
            field,n=memory(history,old,axes,volume,rates,(10_000,np.inf))
            row=rates.loc[old]
            assert row["asof_day"]<=day-pd.Timedelta(days=lag)
            factor=float(row["mu"])/(float(row["mu"])+0.35) if n else 0.0
            memories[lag]=(field,n,factor)
        if split!="validation" and gates is None:
            evidence=pd.DataFrame(tuning).groupby(["lag","layout","scale"],as_index=False)["event_nll"].mean()
            selected=evidence.sort_values(["event_nll","scale"]).drop_duplicates(["lag","layout"])
            gates={(r.lag,r.layout):float(r.scale) for r in selected.itertuples()}
            evidence.to_csv(out/"validation_grid.csv",index=False)
            selected.to_csv(out/"frozen_scale.csv",index=False)
        for lag,layout in STATES:
            q=np.asarray(reference[index]) if lag==2 else predict(ensemble,context,iday,device,static,lag,layout)
            q=np.maximum(q.astype(np.float64),FLOOR)
            q/=q.sum()
            field,n,factor=memories[lag]
            log_ratio=sum(marginal_residual(q,field))*factor/3
            if split=="validation":
                for w in GATE_SCALE:
                    p=mass_change(q,log_ratio,w,"all_views")
                    tuning.extend({"lag":lag,"layout":layout,"scale":w,"event_nll":value}
                                  for value in -np.log(p[coords]/volume[coords]))
                continue
            for recipe,w in (("raw",0.0),("original_gate",1.0),("delay_tuned_gate",gates[lag,layout])):
                p=mass_change(q,log_ratio,w,"all_views")
                assert abs(p.sum()-1)<1e-9
                scores.append(target[["event_id","band"]].assign(split=split,day=day,lag=lag,layout=layout,recipe=recipe,scale=w,
                              front_asof=day-pd.Timedelta(days=2),max_catalogue_day=day-pd.Timedelta(days=lag),history_cd=n,
                              xyz_nll=-np.log(p[coords]/volume[coords]),**volume_hits(p,volume,coords)))
        if (index+1)%30==0:
            print(f"Scored {index+1}/{len(original)} dates",flush=True)
    result=pd.concat(scores,ignore_index=True)
    assert not result.duplicated(["event_id","lag","layout","recipe"]).any()
    prior=pd.read_csv(MAIN/"core/results/event_scores.csv").query("base == 'front_only' and scheme == 'rate_legacy'").set_index("event_id")
    baseline=result.query("lag == 2 and recipe == 'original_gate'").set_index("event_id")
    np.testing.assert_allclose(baseline["xyz_nll"],prior.loc[baseline.index,"xyz_nll"],atol=1e-9,rtol=0)
    np.testing.assert_array_equal(baseline[["hit1","hit5"]],prior.loc[baseline.index,["hit1","hit5"]])
    result.to_csv(out/"event_scores.csv",index=False)
    paired=result.merge(baseline[["xyz_nll"]].rename(columns={"xyz_nll":"d2_nll"}),on="event_id",validate="many_to_one")
    rows=[]
    for key,group in paired.groupby(["split","lag","layout","recipe"]):
        diff=group["xyz_nll"]-group["d2_nll"]
        lo,hi=paired_interval(group["day"],diff)
        rows.append(dict(zip(("split","lag","layout","recipe"),key),events=len(group),nll=group["xyz_nll"].mean(),
                         delta_D2=diff.mean(),lo=lo,hi=hi,hit1=group["hit1"].sum(),hit5=group["hit5"].sum()))
    pd.DataFrame(rows).to_csv(out/"summary.csv",index=False)
    count_part(rates,result).to_csv(out/"count_joint_summary.csv",index=False)
    (out/"audit.json").write_text(json.dumps({"event_cases":len(baseline),"same_front_all_arms":True,
        "exact_D2_incumbent_reproduced":True,"target_date":"historical 2022 for scale, later for scoring",
        "dated":"retain original lag assignments of known days; missing latest maps receive neutral zero after standardization",
        "shift":"shift the complete older nine-frame window", "fixed_weights_read_before_all_evaluation":True},indent=2),encoding="utf-8")


if __name__=="__main__":
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--out",type=Path,required=True)
    options=opts.parse_args()
    with threadpool_limits(limits=1):
        run(options.out.resolve())
