"""Check pre-2023 rankability of a conservative alert probability guard."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"dongtan_deep_experiments_20261205/cross_view"))
from paired_effects import paired_interval


def guard(p,q,sparse,rule):
    if rule=="production_update":
        return q
    if rule=="baseline":
        return p
    if rule=="half_blend":
        return 0.5*p+0.5*q
    if rule=="half_blend_if_sparse":
        return np.where(sparse,0.5*p+0.5*q,q)
    if rule=="revert_if_sparse":
        return np.where(sparse,p,q)
    return np.where(sparse,np.maximum(q,0.75*p),q)


def run():
    out=HERE/"sparse_guard"
    out.mkdir(exist_ok=False)
    data=pd.read_csv(HERE/"results_exact/regional_forecasts.csv",parse_dates=["day","known_max","report_source_day"])
    sample=data.loc[data["region"].eq("corrected") & data["model"].eq("corrected")
                    &data["calibration"].isin(["raw_poisson","online_gamma_operations"])].copy()
    keys=["split","day","budget","observed","recent_cd","support","operation"]
    old=sample.pivot(index=keys,columns="calibration",values="risk").reset_index()
    assert not old.isna().any().any()
    assert (sample["known_max"]<=sample["day"]-pd.Timedelta(days=2)).all()
    computed=[]
    rules=("production_update","baseline","half_blend","half_blend_if_sparse","revert_if_sparse","sparse_floor_75pct")
    for rule in rules:
        pred=guard(old["raw_poisson"],old["online_gamma_operations"],old["recent_cd"].lt(5),rule).clip(1e-12,1-1e-12)
        actual=old["observed"].astype(int)
        log=-np.where(actual,np.log(pred),np.log1p(-pred))
        computed.append(old.assign(model=rule,pred=pred,brier=(pred-actual)**2,log_loss=log))
    all_scores=pd.concat(computed,ignore_index=True)
    validation=all_scores.query("split == '2022_H2_internal'")
    selection=validation.groupby("model")["log_loss"].mean().sort_values().rename("log_loss").reset_index()
    selected=selection.iloc[0]["model"]
    selection.to_csv(out/"selection_2022.csv",index=False)
    baseline=all_scores.query("model == 'production_update'")[keys+["log_loss"]].rename(columns={"log_loss":"ref_log_loss"})
    all_scores=all_scores.merge(baseline,on=keys,validate="many_to_one")
    ranges=pd.concat([all_scores.assign(scope="all"),all_scores.assign(scope=all_scores["support"])],ignore_index=True)
    summaries=[]
    for identifiers,part in ranges.groupby(["split","budget","scope","model"]):
        split,budget,scope,model=identifiers
        difference=part["log_loss"]-part["ref_log_loss"]
        lo,hi=paired_interval(part["day"],difference)
        summaries.append({"split":split,"budget":budget,"scope":scope,"model":model,"days":len(part),
                          "observed":part["observed"].sum(),"expected":part["pred"].sum(),"brier":part["brier"].mean(),
                          "log_loss":part["log_loss"].mean(),"delta_prod_calibration":difference.mean(),"lo":lo,"hi":hi})
    result=pd.DataFrame(summaries)
    all_scores.to_csv(out/"daily_scores.csv",index=False)
    result.to_csv(out/"summary.csv",index=False)
    (out/"audit.json").write_text(json.dumps({"selected":str(selected),"learning":"only internal 2022 H2 scores choose rule",
        "interpretation":"post-hoc diagnostic motivated by 93-day sparse underprediction; no change to main calibration",
        "all_probabilities_same_daily_region":True},indent=2),encoding="utf-8")
    print(selection.to_string(index=False))
    print(result.loc[result["model"].eq(selected)&result["scope"].eq("all")].to_string(index=False))


if __name__=="__main__":
    run()
