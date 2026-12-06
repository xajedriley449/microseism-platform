"""Close out strict-geometric 6306 transfer with missing-donor and early-window tests."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREVIOUS=ROOT/"dongtan_validation_optimization_20261205/cross"
sys.path.insert(0,str(PREVIOUS))
from run_fixed_cohort_transfer import GRID, MINING_ORDER, Replay, _paired_14day_interval, _sha, tune


CASES=(("static","static"),("lagged_front","end0"))
THRESHOLDS=("cd","d")
CUTS=(2,5,9,19,39)


def choices_without(replay, donors):
    inner=[]
    for i,face in enumerate(donors[1:],1):
        training=donors[:i]
        assert all(replay.events[d]["day"].max()<replay.events[face]["day"].min() for d in training)
        for family,timing in CASES:
            for threshold in THRESHOLDS:
                inner.append(replay.evaluate(face,training,100,threshold,family,timing,GRID,full=False))
    grid=pd.concat(inner,ignore_index=True)
    selection,_,summary,_=tune(grid,"6306")
    return selection,summary.assign(validation_folds=",".join(donors[1:]))


def delete_mean(group, blocks):
    stats=group.assign(block=blocks).groupby("block")["delta"].agg(["size","sum"])
    stats=stats.loc[stats["size"].lt(len(group))]
    if stats.empty:
        return np.nan,np.nan,None,np.nan
    scores=(group["delta"].sum()-stats["sum"])/(len(group)-stats["size"])
    influence=(scores-group["delta"].mean()).abs()
    key=influence.idxmax()
    return scores.min(),scores.max(),str(key),scores.loc[key]


def evaluate_windows(pairs):
    windows=[pairs.assign(window="all"),pairs.loc[pairs["prior_cd"].ge(10)].assign(window="ge10"),
             pairs.loc[pairs["initial_400m"]].assign(window="physical_first_400m")]
    windows.extend(pairs.loc[pairs["prior_cd"].le(cut)].assign(window=f"le{cut}") for cut in CUTS)
    stats=[]
    for key,part in pd.concat(windows,ignore_index=True).groupby(["group","family","threshold","window"],sort=True):
        part=part.reset_index(drop=True)
        deltas=part["delta"]
        block=(part["day"]-part["day"].min()).dt.days//14
        interval=_paired_14day_interval(part,part["day"].min(),deltas)
        leave_event=delete_mean(part,part["event_id"])
        leave_day=delete_mean(part,part["day"].dt.date)
        leave_block=delete_mean(part,block)
        day_average=part.groupby("day")["delta"].mean()
        stats.append(dict(zip(["group","family","threshold","window"],key),
            events=len(part),days=len(day_average),blocks_14d=block.nunique(),
            first_day=part["day"].min(),last_day=part["day"].max(),
            nll_geometry=part["baseline_nll"].mean(),nll_transferred=part["nll"].mean(),
            delta_event_mean=deltas.mean(),delta_equal_day_mean=day_average.mean(),
            improve_events=int(deltas.lt(-1e-10).sum()),improve_days=int(day_average.lt(-1e-10).sum()),
            lo=interval[0] if interval else np.nan,hi=interval[1] if interval else np.nan,
            hit20_base=part["baseline_hit20"].sum(),hit20_transferred=part["hit20"].sum(),
            leave_event_delta_min=leave_event[0],leave_event_delta_max=leave_event[1],
            most_influential_event=leave_event[2],delta_without_that_event=leave_event[3],
            leave_day_delta_min=leave_day[0],leave_day_delta_max=leave_day[1],
            most_influential_day=leave_day[2],delta_without_that_day=leave_day[3],
            leave_14d_block_delta_min=leave_block[0],leave_14d_block_delta_max=leave_block[1]))
    return pd.DataFrame(stats)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    replay=Replay()
    donors=MINING_ORDER[:-1]
    receiver=MINING_ORDER[-1]
    assert receiver=="6306"
    old=pd.read_csv(PREVIOUS/"results/frozen_choices.csv")
    old=old.loc[old["face"].eq(6306) & old["policy"].eq("fading")]
    frozen={(x.threshold,x.family,x.timing,x.policy):(x.alpha,x.half) for x in old.itertuples()}
    all_scored=[]
    fitted=[]
    tuning=[]
    configurations=[("all_frozen",donors,frozen)]
    for omitted in donors:
        retain=tuple(f for f in donors if f!=omitted)
        retuned,detail=choices_without(replay,retain)
        tuning.append(detail.assign(omitted=omitted))
        configurations.extend([(f"drop_{omitted}_frozen",retain,frozen),(f"drop_{omitted}_retuned",retain,retuned)])
    for group,portfolio,selected in configurations:
        for family,timing in CASES:
            for threshold in THRESHOLDS:
                a,h=selected[(threshold,family,timing,"fading")]
                table=replay.evaluate(receiver,portfolio,100,threshold,family,timing,
                                      [("baseline",0,0),("fading",a,h)],full=True)
                base=table.query("policy == 'baseline'")[["event_id","nll","hit20"]].rename(
                    columns={"nll":"baseline_nll","hit20":"baseline_hit20"})
                model=table.query("policy == 'fading'").merge(base,on="event_id",validate="one_to_one")
                assert model.loc[model["front_source"].eq("daily"),"release_day"].le(model.loc[model["front_source"].eq("daily"),"day"]-pd.Timedelta(days=2)).all()
                best=model.assign(group=group,delta=model["nll"]-model["baseline_nll"],
                                  initial_400m=model["day"].isin(replay.daily.index[replay.daily["in_primary_scope"]]))
                all_scored.append(best)
                fitted.append({"group":group,"portfolio":";".join(portfolio),"family":family,
                               "threshold":threshold,"alpha":a,"half":h,"last_donor_day":max(replay.events[x]["day"].max() for x in portfolio),
                               "first_receiver_day":replay.events[receiver]["day"].min()})
        print(f"{group} complete",flush=True)
    pairs=pd.concat(all_scored,ignore_index=True)
    columns=["family","threshold","event_id"]
    reference=pairs.query("group == 'all_frozen'").set_index(columns).sort_index()
    for name, group in pairs.groupby("group"):
        target=group.set_index(columns).sort_index()
        assert target.index.equals(reference.index)
        np.testing.assert_allclose(target["baseline_nll"],reference["baseline_nll"],rtol=0,atol=0)
        np.testing.assert_array_equal(target["prior_cd"],reference["prior_cd"])
        np.testing.assert_array_equal(target["day"],reference["day"])
    existing=pd.read_csv(PREVIOUS/"results/event_scores.csv").query("face == 6306 and buffer_m == 100 and policy == 'fading'")
    existing=existing.loc[existing["timing"].isin(["static","end0"])].set_index(columns).sort_index()
    assert existing.index.equals(reference.index)
    np.testing.assert_allclose(existing["nll"],reference["nll"],rtol=0,atol=1e-11)
    np.testing.assert_array_equal(existing["hit20"],reference["hit20"])
    fit_manifest=pd.DataFrame(fitted)
    assert fit_manifest["last_donor_day"].lt(fit_manifest["first_receiver_day"]).all()
    pairs.to_csv(out/"event_scores.csv",index=False)
    fit_manifest.to_csv(out/"frozen_choices.csv",index=False)
    pd.concat(tuning,ignore_index=True).to_csv(out/"earlier_only_inner_choices.csv",index=False)
    stats=evaluate_windows(pairs)
    stats.to_csv(out/"summary.csv",index=False)
    closeout={"same_6306_event_set_each_omission":True,"same_baseline_phase_and_D_minus_2_front":True,
       "old_all_donors_exactly_reproduced":True,"target_event_scores":len(pairs),"event_family_threshold_keys":len(reference),
       "donor_omission_rules":"fixed earlier choices omit only in fitting; full retrospective omission also excludes omitted face from nested earlier validation",
       "stage_sensitivity":"fixed cutoffs on count of 6306 C+D available through D−2. First 400 m uses archived D−2 advancement",
       "interval":"paired 14-day block resample where at least 3 blocks; separate leave-event, day, block influence; no stage threshold fitted to 6306",
       "archive_input_sha256":_sha(PREVIOUS/"results/frozen_choices.csv")}
    (out/"audit.json").write_text(json.dumps(closeout,indent=2),encoding="utf-8")
    print(stats.query("window == 'le9' and family == 'lagged_front'")[['group','threshold','events','days','delta_event_mean','leave_day_delta_max']].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out.resolve())
