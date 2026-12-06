"""Repeat the sparse-support recommendation using exactly the forecast grid."""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from run_prequential_gate import CACHE,DEEP,MAIN,model_weights,mixture,paired_interval,read_catalogue


def support(catalogue,dates):
    records=[]
    for day in dates:
        age=(day-catalogue["day"]).dt.days
        earlier=catalogue.loc[age.between(2,60) & catalogue["energy_j"].ge(10_000)]
        assert earlier.empty or earlier["day"].max()<=day-pd.Timedelta(days=2)
        records.append({"day":day,"history_cd":len(earlier)})
    return pd.DataFrame(records)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    with np.load(CACHE/"axes.npz") as path:
        axes=tuple(path[f"{axis}_edges"] for axis in "zyx")
    catalogue,_=read_catalogue(axes)
    train=pd.read_csv(MAIN/"forward/results/reconstructed_2022_scores.csv",parse_dates=["day"])
    held=pd.read_csv(DEEP/"cross_view/results/event_scores.csv",parse_dates=["day"])
    score=pd.concat([train,held],ignore_index=True)
    arms={"all_views_rate_gated":"high_nll","all_views_multienergy":"multi_nll"}
    common=score.loc[score["arm"].isin(arms)].pivot(index=["split","day","event_id"],columns="arm",values="xyz_nll").reset_index().rename(columns=arms)
    for budget in (1,5):
        hit=score.loc[score["arm"].isin(arms)].pivot(index=["split","day","event_id"],columns="arm",values=f"hit{budget}").reset_index()
        hit=hit.rename(columns={"all_views_rate_gated":f"high_hit{budget}","all_views_multienergy":f"multi_hit{budget}"})
        common=common.merge(hit,on=["split","day","event_id"],validate="one_to_one")
    counts=support(catalogue,common["day"].unique())
    common=common.merge(counts,on="day",validate="many_to_one")
    old=pd.read_csv(MAIN/"forward/history_support/paired_event_support.csv")[["event_id","n_high_60d"]]
    common=common.merge(old,on="event_id",validate="one_to_one").rename(columns={"n_high_60d":"legacy_history_cd"})
    validation=common.loc[common["split"].eq("validation")]
    rules=[("constant",0,0.0),("constant",0,1.0)]
    rules.extend((x,n,w) for x in ("threshold","soft") for n in (0,1,2,4,8,16) for w in (0.25,0.5,1.0) if x=="threshold" or n>0)

    def rank(frame):
        result=[]
        for rule,n,w in rules:
            coef=model_weights(frame,rule,n,w)
            loss=mixture(frame,coef)
            daily=frame.assign(loss=loss).groupby("day")["loss"].mean()
            result.append({"rule":rule,"scale":n,"cap":w,"mean_weight":coef.mean(),"active_day_nll":daily.mean(),"event_nll":loss.mean()})
        return pd.DataFrame(result).sort_values(["active_day_nll","mean_weight","scale"])

    grid=rank(validation)
    winner=grid.iloc[0]
    selected=(str(winner["rule"]),int(winner["scale"]),float(winner["cap"]))
    grid.to_csv(out/"validation_grid.csv",index=False)
    drop=[]
    for day in validation["day"].unique():
        result=rank(validation.loc[validation["day"].ne(day)]).iloc[0]
        drop.append({"excluded":day,**result.to_dict()})
    pd.DataFrame(drop).to_csv(out/"leave_validation_day_out.csv",index=False)
    common=common.assign(weight_exact_frozen=model_weights(common,*selected))
    if selected[0]=="threshold" and selected[2]==1:
        for budget in (1,5):
            common[f"exact_hit{budget}"]=np.where(common["weight_exact_frozen"].eq(1),common[f"multi_hit{budget}"],common[f"high_hit{budget}"])
    common["revised_nll"]=mixture(common,common["weight_exact_frozen"])
    common["delta"]=common["revised_nll"]-common["high_nll"]
    common["support"]=np.select([common["history_cd"].eq(0),common["history_cd"].lt(5)],["zero","one_to_four"],default="five_plus")
    common.to_csv(out/"event_scores.csv",index=False)
    results=[]
    labelled=pd.concat([common,common.assign(support="all")],ignore_index=True)
    for (split,band),group in labelled.groupby(["split","support"]):
        lo,hi=paired_interval(group["day"],group["delta"])
        results.append({"split":split,"support":band,"events":len(group),"active_days":group["day"].nunique(),
                        "change_in_counts":int(group["history_cd"].ne(group["legacy_history_cd"]).sum()),
                        "high_nll":group["high_nll"].mean(),"exact_gate_nll":group["revised_nll"].mean(),
                        "mean_weight":group["weight_exact_frozen"].mean(),"delta":group["delta"].mean(),"lo":lo,"hi":hi,
                        "baseline_hit1":group["high_hit1"].sum(),"baseline_hit5":group["high_hit5"].sum(),
                        "exact_hit1":group["exact_hit1"].sum() if "exact_hit1" in group else np.nan,
                        "exact_hit5":group["exact_hit5"].sum() if "exact_hit5" in group else np.nan})
    table=pd.DataFrame(results)
    table.to_csv(out/"summary.csv",index=False)
    (out/"locked.json").write_text(json.dumps({"rule":selected[0],"scale":selected[1],"cap":selected[2],
        "n_validation_events":len(validation),"n_validation_events_under_5":int(validation["history_cd"].lt(5).sum()),
        "n_validation_sparse_days":int(validation.loc[validation["history_cd"].lt(5),"day"].nunique()),
        "legacy_flag_not_used":True,"criterion":"equal active-day NLL during 2022 only"},indent=2),encoding="utf-8")
    print(f"Selected {selected}; exact validation under 5: {validation['history_cd'].lt(5).sum()}",flush=True)
    print(table.query("support == 'all'").to_string(index=False))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,required=True)
    args=arg.parse_args()
    run(args.out.resolve())
