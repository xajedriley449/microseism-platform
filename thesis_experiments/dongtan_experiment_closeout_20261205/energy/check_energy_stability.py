"""Check whether frozen location results survive energy weighting and higher thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MAIN=ROOT/"dongtan_mainline_review_20261205"
LAST=ROOT/"dongtan_validation_optimization_20261205"
PROJECT=ROOT/"chazhi_6306_new6"


def base_cases():
    normal=pd.read_csv(PROJECT/"data/source/events_local.csv")[["event_id","energy_j"]]
    late=pd.read_csv(PROJECT/"results/6306_frozen_temporal_extension_v1/extension_events_local.csv")[["event_id","energy_j"]]
    catalogue=pd.concat([normal,late],ignore_index=True)
    assert catalogue["event_id"].is_unique
    core=pd.read_csv(MAIN/"core/results/event_scores.csv",parse_dates=["day"])
    select=core.loc[core["base"].eq("front_only") & core["scheme"].isin(["base","rate_legacy"])].merge(
        catalogue,on="event_id",validate="many_to_one")
    return select,["event_id","day","energy_j","split"]


def pairs(table,which,base,ids,name):
    columns=["xyz_nll","hit1","hit5"]
    a=table.loc[table[which[0]].eq(which[1]),ids+columns].rename(columns={x:f"new_{x}" for x in columns})
    b=table.loc[table[base[0]].eq(base[1]),ids+columns].rename(columns={x:f"ref_{x}" for x in columns})
    paired=a.merge(b,on=ids,validate="one_to_one")
    assert len(paired)==len(a)==len(b)
    return paired.assign(contrast=name)


def grouped_interval(frame,weight,difference,period):
    binned=frame.assign(product=weight*difference,weight=np.asarray(weight)).groupby(period)[["product","weight"]].sum()
    if len(binned)<2:
        return (np.nan,np.nan)
    pick=np.random.default_rng(6425).integers(len(binned),size=(4000,len(binned)))
    value=binned["product"].to_numpy()[pick].sum(1)/binned["weight"].to_numpy()[pick].sum(1)
    return np.quantile(value,[.025,.975])


def summarize(paired):
    rows=[]
    weights={"equal":lambda e:np.ones(len(e)),"log_weight":lambda e:np.log1p(e/10_000),
             "capped_energy":lambda e:np.minimum(e/10_000,10)}
    for (contrast,split),frame in paired.groupby(["contrast","split"]):
        first=frame["day"].min()
        for floor in (10_000,30_000,50_000,100_000):
            match=frame.loc[frame["energy_j"].ge(floor)].copy()
            if match.empty:
                continue
            diff=match["new_xyz_nll"]-match["ref_xyz_nll"]
            for use, function in weights.items():
                w=np.asarray(function(match["energy_j"]))
                months=grouped_interval(match,w,diff,match["day"].dt.to_period("M"))
                blocks=grouped_interval(match,w,diff,(match["day"]-first).dt.days//14)
                rows.append({"contrast":contrast,"split":split,"threshold_j":floor,"weighting":use,
                    "events":len(match),"days":match["day"].nunique(),"effective_events":w.sum()**2/(w@w),
                    "ref_nll":np.average(match["ref_xyz_nll"],weights=w),"new_nll":np.average(match["new_xyz_nll"],weights=w),
                    "delta":np.average(diff,weights=w),"month_lo":months[0],"month_hi":months[1],
                    "block14_lo":blocks[0],"block14_hi":blocks[1],
                    "delta_hit1_rate":np.average(match["new_hit1"].astype(int)-match["ref_hit1"].astype(int),weights=w),
                    "delta_hit5_rate":np.average(match["new_hit5"].astype(int)-match["ref_hit5"].astype(int),weights=w),
                    "ref_hit1":int(match["ref_hit1"].sum()),"new_hit1":int(match["new_hit1"].sum()),
                    "ref_hit5":int(match["ref_hit5"].sum()),"new_hit5":int(match["new_hit5"].sum())})
    return pd.DataFrame(rows)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    core,keys=base_cases()
    recorded=[pairs(core,("scheme","rate_legacy"),("scheme","base"),keys,"within_model_calibration")]
    kde=pd.read_csv(PROJECT/"results/strict_d2_history_100j_v1/event_scores.csv",parse_dates=["date"])
    kde=kde.query("model == 'KDE' and split == 'evaluation'").rename(columns={"date":"day","xyz_density_nll":"xyz_nll","hit_1pct":"hit1","hit_5pct":"hit5"})
    main=core.loc[core["split"].eq("evaluation") & core["scheme"].eq("rate_legacy")]
    assert len(kde)==len(main)==139
    kde=kde.merge(main[["event_id","energy_j"]],on="event_id",validate="one_to_one").assign(scheme="kde")
    recorded.append(pairs(pd.concat([main,kde]),("scheme","rate_legacy"),("scheme","kde"),keys,"optimized_3views_vs_KDE"))
    later=pd.read_csv(LAST/"history/external_policy_scores.csv",parse_dates=["day"]).assign(split="independent")
    recorded.append(pairs(later,("policy","exact_2022_threshold"),("policy","high_only"),keys,"independent_sparse_switch"))
    combined=pd.concat(recorded,ignore_index=True)
    counts=combined.groupby(["contrast","split"])["event_id"].nunique()
    assert counts.to_dict()=={("independent_sparse_switch","independent"):60,("optimized_3views_vs_KDE","evaluation"):139,
        ("within_model_calibration","evaluation"):139,("within_model_calibration","extension"):10}
    assert combined["energy_j"].ge(10_000).all()
    combined.to_csv(out/"paired_event_energy.csv",index=False)
    report=summarize(combined)
    report.to_csv(out/"threshold_and_weight_summary.csv",index=False)
    (out/"protocol.json").write_text(json.dumps({"objective":"diagnostic scores of frozen conditional C+D fields at increasingly high observed energy; not re-fitted D only maps",
        "weights":"equal, log1p(E/10 kJ), min(E/10 kJ,10); no weight or threshold selection", "fixed_area":"same archived 1% and 5% physical volume",
        "uncertainty":"calendar month and fixed 14-day block paired weighted bootstrap"},indent=2),encoding="utf-8")
    print(report.query("weighting == 'equal'")[["contrast","split","threshold_j","events","delta","block14_lo","block14_hi"]].to_string(index=False))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,required=True)
    options=arg.parse_args()
    run(options.out.resolve())
