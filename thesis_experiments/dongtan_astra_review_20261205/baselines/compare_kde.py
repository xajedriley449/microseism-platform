"""Compare a frozen 3D network with engineering and historical KDEs on identical events."""
from pathlib import Path
from functools import lru_cache
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/"dongtan_deep_experiments_20261205/cross_view"))
sys.path.insert(0, str(ROOT/"dongtan_mainline_review_20261205/core"))
from run_causal_fusion import load, memory, CACHE
from evaluate_factorial import volume_hits
from paired_effects import paired_interval
import json

def main():
    events,rates=load()
    with np.load(CACHE/"axes.npz") as a:
        axes=tuple(a[k+"_edges"] for k in "zyx")
    dz,dy,dx=map(np.diff,axes)
    vol=dz[:,None,None]*dy[None,:,None]*dx[None,None,:]
    features=["z_m","local_y_m","local_x_m"]
    e=events.copy()
    for key,edge in zip(features,axes):
        e=e.loc[e[key].ge(edge[0]) & e[key].lt(edge[-1])]
    train=e[e.energy_j.ge(10000)&e.day.le("2021-12-31")].copy()
    prod=pd.read_csv(ROOT/"chazhi_6306_new6/data/reference/production_daily.csv",parse_dates=["source_day"])
    reports=prod.loc[prod.chainage_valid.eq(1)].set_index("source_day").cumulative_m
    train["front"]=reports.reindex(train.day-pd.Timedelta(days=2)).to_numpy()
    sigma=[w/np.median(np.diff(axis)) for w,axis in zip((15,45,45),axes)]
    unif=vol/vol.sum()
    def histogram(points):
        hist,_=np.histogramdd(points,bins=axes)
        sm=gaussian_filter(hist,sigma,mode="constant")*vol
        return .98*sm/sm.sum()+.02*unif if sm.sum() else unif
    fixed=histogram(train[features].to_numpy())
    movable=train.dropna(subset=["front"])
    @lru_cache(maxsize=2)
    def moving(cumulative):
        p=movable[features].to_numpy().copy()
        p[:,2]+=cumulative-movable.front.to_numpy()
        return histogram(p)
    ids=json.loads((CACHE/"cohort.json").read_text(encoding="utf-8"))
    options=[(bg,w) for bg in ("fixed","front") for w in (0,.25,.5,.75,1) if w<1 or bg=="fixed"]
    def generate(case):
        day=pd.Timestamp(case["date"])
        h,_=memory(e,day,axes,vol,rates,(10000,np.inf))
        current=reports.get(day-pd.Timedelta(days=2),np.nan)
        base={"fixed":fixed,"front":moving(current) if np.isfinite(current) else fixed}
        cells=tuple(np.array([v["cell"] for v in case["events"]]).T)
        return base,h,cells
    val=[]
    for case in (r for r in ids if r["split"]=="validation"):
        base,h,cells=generate(case)
        for bg,w in options:
            density=((1-w)*base[bg][cells]+w*h[cells])/vol[cells]
            val.extend(dict(bg=bg,w=w,nll=t) for t in -np.log(density))
    grid=pd.DataFrame(val).groupby(["bg","w"]).nll.agg(["size","mean"]).reset_index()
    assert grid["size"].eq(36).all()
    grid.to_csv(OUT/"validation.csv",index=False)
    pick=grid.sort_values(["mean","bg","w"]).iloc[0]
    candidates={"selected":(pick.bg,pick.w),"recent_only":("fixed",1.0),"aligned_only":("front",0.0)}
    scores=[]
    for case in (r for r in ids if r["split"]!="validation"):
        base,h,cells=generate(case)
        for label,(bg,w) in candidates.items():
            p=(1-w)*base[bg]+w*h
            assert abs(p.sum()-1)<1e-8
            hits=volume_hits(p,vol,cells)
            xy_density = p.sum(axis=0)[cells[1], cells[2]] / (dy[cells[1]] * dx[cells[2]])
            xy_nll = -np.log(xy_density)
            xyz_nll = -np.log(p[cells] / vol[cells])
            for i, ev in enumerate(case["events"]):
                scores.append(dict(split=case["split"],day=case["date"],event_id=ev["event_id"],model=label,
                     nll=xyz_nll[i], kde_xy_nll=xy_nll[i], kde_z_cond_nll=xyz_nll[i] - xy_nll[i],
                     hit1=hits["hit1"][i],hit5=hits["hit5"][i]))
    ref=pd.read_csv(ROOT/"dongtan_mainline_review_20261205/core/results/event_scores.csv").query("arm=='front_only/rate_legacy'")
    res=pd.DataFrame(scores).merge(ref[["event_id","day","split","xyz_nll","xy_nll","z_given_xy_nll"]],on=["event_id","day","split"],validate="many_to_one")
    np.testing.assert_allclose(res.xyz_nll, res.xy_nll + res.z_given_xy_nll, atol=1e-7, rtol=0)
    res["day"]=pd.to_datetime(res.day)
    res.to_csv(OUT/"event_comparison.csv",index=False)
    out=[]
    by_component=[]
    for (split,name),df in res.groupby(["split","model"]):
        assert len(df)=={"evaluation":139,"extension":10}[split]
        delta=df.xyz_nll-df.nll
        lo,hi=paired_interval(df.day,delta)
        out.append(dict(split=split,model=name,n=len(df),nll=df.nll.mean(),hit1=df.hit1.sum(),hit5=df.hit5.sum(),
                        neural_minus_reference=delta.mean(),month_low=lo,month_high=hi))
        for component, network, kernel in (("xy","xy_nll","kde_xy_nll"),("z_given_xy","z_given_xy_nll","kde_z_cond_nll")):
            paired=df[network]-df[kernel]
            a,b=paired_interval(df.day,paired)
            by_component.append(dict(split=split, model=name, component=component, n=len(df),
                                     network_nll=df[network].mean(), reference_nll=df[kernel].mean(),
                                     network_minus_reference=paired.mean(), month_low=a, month_high=b))
    pd.DataFrame(out).to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(by_component).to_csv(OUT/"component_comparison.csv",index=False)
    print("training events, with front",len(train),len(movable),"selected",pick.to_dict())
    print(pd.DataFrame(out).to_string(index=False))
if __name__=="__main__": main()

