"""Test a sparse-history rule on genuine earlier 6306 events, then freeze it for later forecasts."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEEP = ROOT/"dongtan_deep_experiments_20261205"
MAIN = ROOT/"dongtan_mainline_review_20261205"
PROJECT = ROOT/"chazhi_6306_new6"
CACHE = ROOT/"dongtan_multilevel_coupling_20261205/coupling/results_convgru"
sys.path.insert(0,str(DEEP/"cross_view"))
from paired_effects import paired_interval


LOW = 100
HIGH = 10_000
LONG = 60
PLANE_AXES = ((1,2),(0,2),(0,1))


def read_catalogue(axes):
    archive = pd.read_csv(PROJECT/"data/source/events_local.csv")
    ext = pd.read_csv(PROJECT/"results/6306_frozen_temporal_extension_v1/extension_events_local.csv")
    columns = ["z_m","local_y_m","local_x_m"]
    full = pd.concat([archive,ext],ignore_index=True)
    full["day"] = pd.to_datetime(full["timestamp"].str[:10],format="%Y-%m-%d")
    exact = np.logical_and.reduce([full[c].between(a[0],a[-1]) for c,a in zip(columns,axes)])
    exact_rows = full.loc[exact & full["energy_j"].ge(LOW)].copy()
    assert exact_rows["event_id"].is_unique
    return exact_rows,full.loc[~exact & full["in_study_domain"] & full["energy_j"].ge(HIGH)].copy()


def cells_for(rows, axes):
    return tuple(np.minimum(len(e)-2,np.searchsorted(e,rows[c].to_numpy(),side="right")-1)
                 for e,c in zip(axes,("z_m","local_y_m","local_x_m")))


def daily_memory(history, day, axes, weights_by_age):
    age = (day-history["day"]).dt.days
    allowed = age.between(2,LONG)
    window = history.loc[allowed]
    assert window.empty or window["day"].max() <= day-pd.Timedelta(days=2)
    widths = [np.diff(a) for a in axes]
    gscale = (15.0,45.0,45.0)
    planes = []
    for group in (window["energy_j"].ge(HIGH),window["energy_j"].lt(HIGH)):
        selected = window.loc[group]
        cells = cells_for(selected,axes)
        age_original = age.loc[selected.index].to_numpy()
        decay = weights_by_age[age_original] if len(selected) else np.empty(0)
        fields=[]
        for i,j in PLANE_AXES:
            area=widths[i][:,None]*widths[j][None,:]
            shape=area.shape
            if selected.empty:
                fields.append(area/area.sum())
                continue
            destination=np.ravel_multi_index((cells[i],cells[j]),shape)
            weighted=np.bincount(destination,decay,minlength=math_product(shape)).reshape(shape)
            sigmas=tuple(gscale[k]/np.median(widths[k]) for k in (i,j))
            new=gaussian_filter(weighted,sigma=sigmas,mode="constant")*area
            fields.append(0.98*new/new.sum()+0.02*area/area.sum())
        planes.append(fields)
    n_high=int(window["energy_j"].ge(HIGH).sum())
    n_low=len(window)-n_high
    return planes,n_high,n_low


def math_product(shape):
    return shape[0]*shape[1]


def pair_field(planes):
    a,b,c=planes
    q=np.sqrt(a[None]*b[:,None]*c[:,:,None])
    return q/q.sum()


def memory_scores(catalogue, axes):
    data=[]
    weights=np.exp(-(np.arange(LONG+1)-2)/21)
    targets=catalogue.loc[catalogue["energy_j"].ge(HIGH) & catalogue["day"].lt("2022-01-01")
                          & catalogue["day"].ge("2020-02-24")]
    dz,dy,dx=map(np.diff,axes)
    for day, events in targets.groupby("day"):
        (high,low),n_high,n_low=daily_memory(catalogue,day,axes,weights)
        # When high-energy support is absent, its forecast uses the uniform physical-volume prior.
        joint_high=pair_field(high)
        joint_multi=pair_field([0.6*x+0.4*y for x,y in zip(high,low)] if n_low else high)
        labels=cells_for(events,axes)
        vol=dz[labels[0]]*dy[labels[1]]*dx[labels[2]]
        data.append(events[["event_id","day","energy_j"]].assign(history_cd=n_high,history_ab=n_low,
                     high_nll=-np.log(joint_high[labels]/vol),multi_nll=-np.log(joint_multi[labels]/vol)))
    return pd.concat(data,ignore_index=True)


def mixture(frame,w):
    fraction=np.broadcast_to(w,len(frame))
    with np.errstate(divide="ignore"):
        return -np.logaddexp(np.log1p(-fraction)-frame["high_nll"],np.log(fraction)-frame["multi_nll"])


def model_weights(frame,kind,scale,cap):
    n=frame["history_cd"].to_numpy()
    if kind == "soft":
        return cap*scale/(n+scale)
    if kind == "threshold":
        return cap*(n<=scale)
    return np.full(len(frame),cap)


def selection(frame,weight_by_group):
    diagnostics=[]
    candidates=[("constant",0,w) for w in (0.0,0.25,0.5,1.0)]
    candidates.extend((x,k,cap) for x in ("soft","threshold") for k in (1,3,5,10) for cap in (0.25,0.5,1.0))
    for kind,k,cap in candidates:
        w=model_weights(frame,kind,k,cap)
        nll=mixture(frame,w)
        objective=frame.assign(z=nll).groupby(weight_by_group)["z"].mean().mean()
        diagnostics.append({"rule":kind,"scale":k,"cap":cap,"objective":objective,"n":len(frame),"mean_weight":w.mean()})
    table=pd.DataFrame(diagnostics).sort_values(["objective","mean_weight","scale","rule"])
    winner=table.iloc[0]
    return {"rule":str(winner["rule"]),"scale":int(winner["scale"]),"cap":float(winner["cap"])},table


def joint_rows(frame,params,cohort):
    n=frame["history_cd"]
    result=[]
    for key,w in (("high_only",np.zeros(len(frame))),("multi_only",np.ones(len(frame))),
                  ("constant_half",np.full(len(frame),0.5)),
                  ("predeclared_sparse_shrink",0.5*3/(3+n)),
                  ("earlier_locked",model_weights(frame,params["rule"],params["scale"],params["cap"]))):
        result.append(frame.assign(policy=key,cohort=cohort,weight=w,policy_nll=mixture(frame,w)))
    return pd.concat(result,ignore_index=True)


def later_data(catalogue,backbone):
    source=pd.read_csv(MAIN/"core/results/event_scores.csv",parse_dates=["day"])
    short=source.loc[source["base"].eq(backbone) & source["scheme"].isin(["rate_legacy","multienergy"])]
    table=short.pivot(index=["split","day","event_id"],columns="scheme",values="xyz_nll").reset_index().rename(
        columns={"rate_legacy":"high_nll","multienergy":"multi_nll"})
    high=catalogue.loc[catalogue["energy_j"].ge(HIGH)].groupby("day").size()
    low=catalogue.loc[catalogue["energy_j"].lt(HIGH)].groupby("day").size()
    days=pd.date_range(catalogue["day"].min(),table["day"].max())
    for name,count in (("history_cd",high),("history_ab",low)):
        n=count.reindex(days,fill_value=0).shift(2,fill_value=0).rolling(LONG-1,min_periods=1).sum()
        table[name]=table["day"].map(n).astype(int)
    assert len(table)==149
    return table.assign(backbone=backbone)


def summary(scores):
    results=[]
    for (cohort,policy),part in scores.groupby(["cohort","policy"]):
        ranges = {"all":part,"no_recent_cd":part.loc[part["history_cd"].eq(0)],
                  "sparse_1_4":part.loc[part["history_cd"].between(1,4)],"adequate_ge5":part.loc[part["history_cd"].ge(5)]}
        for group,subset in ranges.items():
            if subset.empty:
                continue
            diff=subset["policy_nll"]-subset["high_nll"]
            ci=paired_interval(subset["day"],diff)
            results.append({"cohort":cohort,"policy":policy,"support":group,"events":len(subset),
                            "weight":subset["weight"].mean(),"high_nll":subset["high_nll"].mean(),
                            "policy_nll":subset["policy_nll"].mean(),"delta":diff.mean(),"ci_low":ci[0],"ci_high":ci[1]})
    return pd.DataFrame(results)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    with np.load(CACHE/"axes.npz") as stored:
        axes=tuple(stored[f"{axis}_edges"] for axis in "zyx")
    catalogue,legacy_flag_excluded=read_catalogue(axes)
    early=memory_scores(catalogue,axes)
    early["quarter"]=early["day"].dt.to_period("Q")
    early["support"] = np.where(early["history_cd"].lt(5),"rare","adequate")
    earliest=early.loc[early["day"].lt("2021-01-01")]
    later_early=early.loc[early["day"].ge("2021-01-01")]
    assert (len(earliest),len(later_early))==(29,486), (len(earliest),len(later_early))
    first,tune2020=selection(earliest,["quarter","support"])
    final,tune_dev=selection(early,["quarter","support"])
    (out/"early_frozen_choices.json").write_text(json.dumps({"before_2021":first,"before_2022":final,
        "rule":"quarter × support equally weighted in older independently generated conditional forecasts",
        "scope":"oldest candidate 3D means constructed from history only; later transfer uses frozen strict ConvGRU fields, no target-period fit"},indent=2),encoding="utf-8")
    tune2020.assign(training="through_2020").to_csv(out/"select_2020.csv",index=False)
    tune_dev.assign(training="through_2021").to_csv(out/"select_2021.csv",index=False)
    all_scores=[joint_rows(later_early,first,"2021_causal_reference")]
    for backbone in ("full","front_only"):
        later=later_data(catalogue,backbone)
        for split,rows in later.groupby("split"):
            all_scores.append(joint_rows(rows,final,f"{split}/{backbone}"))
    aggregate=pd.concat(all_scores,ignore_index=True)
    early.to_csv(out/"earlier_prequential_scores.csv",index=False)
    aggregate.to_csv(out/"event_scores.csv",index=False)
    flags=legacy_flag_excluded.loc[legacy_flag_excluded["day"].ge("2022-01-01"),["event_id","day","z_m","energy_j","local_x_m","local_y_m"]]
    flags.to_csv(out/"bounds_vs_legacy_flags.csv",index=False)
    summary(aggregate).to_csv(out/"summary.csv",index=False)
    print(f"Earlier cases: {len(earliest)} / {len(later_early)}, policies: {first} / {final}",flush=True)


if __name__=="__main__":
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument("--out",type=Path,required=True)
    args=options.parse_args()
    with threadpool_limits(limits=1):
        run(args.out.resolve())
