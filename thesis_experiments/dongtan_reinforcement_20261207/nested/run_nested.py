"""Evaluate an invariant KDE core and triplanar ranking outside that core."""
import numpy as np
import pandas as pd
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"budget"))
from run_budget import FORMAL, intervals, iter_fields

def first_core(kde, volume):
    phys=volume.ravel()
    order=np.argsort(-(kde / volume).ravel(),kind="stable")
    accum=np.cumsum(phys[order])
    count=np.searchsorted(accum,phys.sum()*.01+1e-8,side="right")
    mask=np.zeros(len(order),dtype=bool)
    mask[order[:count]]=True
    ranks=np.empty(len(order),dtype=np.float64)
    ranks[order]=accum
    volume_core=accum[count-1] if count else 0.0
    return mask,ranks,volume_core

def hybrid_rank(kde,tri,volume,coords):
    mask,kde_ranks,core_volume=first_core(kde,volume)
    density=(tri/volume).ravel()
    weights=volume.ravel()
    obs=np.ravel_multi_index(coords,volume.shape)
    ranks=[]
    for i in obs:
        if mask[i]:
            ranks.append(kde_ranks[i])
        else:
            larger=weights[(~mask) & (density>density[i])].sum()
            tied=weights[:i][(~mask[:i]) & (density[:i]==density[i])].sum()
            ranks.append(core_volume+larger+tied+weights[i])
    return np.asarray(ranks)/weights.sum()*100

if __name__=="__main__":
    old=pd.read_csv(HERE.parent/"budget/event_ranks.csv",parse_dates=["day"])
    ref=old.query("model in ['recent_59','paper_triview']")
    ranks=[]
    for ob,vol,coords,_,fields in iter_fields():
        if ob["split"].iloc[0] not in FORMAL:
            continue
        ranks.append(ob.assign(minimum_pct=hybrid_rank(fields["recent_59"],fields["paper_triview"],vol,coords),
                               model="kde_core_then_triview"))
    rank=pd.concat(ranks,ignore_index=True)
    all_scores=pd.concat([ref[ref["split"].isin(FORMAL)][rank.columns],rank],ignore_index=True)
    summary,pairs=[],[]
    for split,data in all_scores.groupby("split"):
        pp=data.pivot(index=["event_id","day"],columns="model",values="minimum_pct")
        nc=pp["kde_core_then_triview"]
        np.testing.assert_array_equal(nc.le(1+1e-11),pp["recent_59"].le(1+1e-11))
        for model,r in pp.items():
            summary.append(dict(split=split,model=model,n=len(r),
                                hit1=r.le(1+1e-11).sum(),hit5=r.le(5+1e-11).sum(),
                                average_hit_0_to_5=np.maximum(1-r/5,0).mean()))
        for ref_name in ["recent_59","paper_triview"]:
            base=pp[ref_name]
            for metric, delta in [
                ("hit5",nc.le(5+1e-11).astype(float)-base.le(5+1e-11).astype(float)),
                ("average_hit_0_to_5",np.maximum(1-nc/5,0)-np.maximum(1-base/5,0))]:
                pairs.append(dict(split=split,metric=metric,reference=ref_name,delta=delta.mean(),
                                  **intervals(pp.index.get_level_values("day"),delta.to_numpy(),FORMAL[split])))
    all_scores.to_csv(HERE/"event_ranks.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(HERE/"summary.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(HERE/"paired_intervals.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(summary).to_string(index=False))
    print(pd.DataFrame(pairs).to_string(index=False))

