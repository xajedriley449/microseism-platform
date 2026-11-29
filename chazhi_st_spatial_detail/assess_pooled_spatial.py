"""Matched contrasts, controls, provenance checks, and report tables."""

from argparse import ArgumentParser
from hashlib import sha256

import numpy as np
import pandas as pd
import torch

from pooled_spatial_data import CNN, FUSED, POOL, STAT, TWO, COLD, OUTPUT, SEEDS, read_json, write_json
from pooled_spatial_scores import BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, compare
from run_cold_start import MIX_WEIGHTS, PLAN_ARMS
from run_pooled_spatial import digest
from run_engineering_additive import load_all
from temporal_design import _daily_advances


ASSESS = OUTPUT/"assessment"


def directories(root):
    for mode in ("rolling","cold"):
        for marker in sorted((root/mode).glob("*/*/verified.json")):
            folder = marker.parent
            yield mode,folder.parent.name,folder.name,folder


def paired(first, second, dates, origin, end, metric, a, b, spatial):
    elapsed = (pd.to_datetime(dates)-pd.Timestamp(origin)).dt.days.to_numpy()//BLOCK_LENGTH
    width = (pd.Timestamp(end)-pd.Timestamp(origin)).days//BLOCK_LENGTH+1
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(width,size=(BOOTSTRAP_DRAWS,width))
    return compare(a,b,metric,first,second,elapsed,draws,min_records=10 if spatial else 1)


def loss_contrasts(native, alternate, mode):
    result = []
    for file,keys,metrics in (("event_scores",["date","event_id","ix","iy"],("mass_nll","hit_5")),
                              ("daily_scores",["date","events"],("count_nll","count_brier"))):
        old,new = [pd.read_csv(p/(file+".csv"),dtype={"event_id":str}) for p in (native,alternate)]
        daily = pd.read_csv(alternate/"daily_scores.csv")
        for arm,group in new.groupby("model"):
            d = daily[daily.model.eq(arm)]
            for cohort in (("all_eligible","full") if mode=="rolling" else ("all_eligible","matched_front")):
                ds = d if cohort=="all_eligible" else d[d.availability.eq("full")] if cohort=="full" else d[d.front]
                now = group[group.date.isin(ds.date)].set_index(keys).sort_index()
                prev = old[old.model.eq(arm)&old.date.isin(ds.date)].set_index(keys).sort_index()
                pd.testing.assert_index_equal(prev.index,now.index)
                for metric in metrics:
                    score = paired(prev[metric],now[metric],now.reset_index().date,ds.date.min(),ds.date.max(),metric,
                                   "native","multiscale",file=="event_scores")
                    result.append({"cohort":cohort,"model":arm,**score})
    return result


def shape_control(folder):
    observations = pd.read_csv(folder/"event_scores.csv",dtype={"event_id":str})
    rates = pd.read_csv(folder/"blind_daily.csv")
    keys = ["date","event_id","ix","iy"]
    data = {}
    for kind in ("cnn","stat"):
        a = observations[observations.model.isin(kind+"_"+a for a in PLAN_ARMS)]
        a = a.pivot(index=keys,columns="model",values="mass_nll")[[kind+"_"+arm for arm in PLAN_ARMS]]
        date = a.reset_index().date
        for pace,mu_key in (("stat","expected_count"),("cnn","cnn_expected_count")):
            mu = rates.pivot(index="date",columns="arm",values=mu_key).reindex(date)[list(PLAN_ARMS)].to_numpy()
            w = mu*MIX_WEIGHTS
            p = (np.exp(-a.to_numpy())*w).sum(axis=1)/w.sum(axis=1)
            data[(kind,pace)] = pd.Series(-np.log(p),index=a.index)
            if kind==pace:
                old = observations[observations.model.eq(kind+"_plan_mix")].set_index(keys).sort_index()
                pd.testing.assert_index_equal(a.index,old.index)
                np.testing.assert_allclose(-np.log(p),old.mass_nll.to_numpy(),atol=8e-7,rtol=0.)
    daily = pd.read_csv(folder/"daily_scores.csv")
    k = data[("stat","stat")]
    results = []
    for source in ("stat","cnn"):
        a,b = data[("stat",source)],data[("cnn",source)]
        res = paired(a,b,k.reset_index().date,daily.date.min(),daily.date.max(),"mass_nll","stat","cnn",True)
        results.append({"fixed_component_means":source,"events":len(a),"stat_nll":a.mean(),"cnn_nll":b.mean(),**res})
    return results


def rolling_lifecycle(folder):
    d = pd.read_csv(folder/"daily_scores.csv")
    result = []
    for (phase,arm),v in d[d.model.isin([CNN,FUSED,"cnn_rollout"])].groupby(["phase","model"]):
        result.append({"phase":phase,"model":arm,"days":len(v),"events":v.events.sum(),"count_nll":v.count_nll.mean(),
                       "count_brier":v.count_brier.mean(),"mass_nll":v.spatial_nll_sum.sum()/v.events.sum() if v.events.sum() else np.nan})
    seq = d[d.model.eq("cnn_rollout")].set_index("date")
    for phase,compare_arm in (("no_history",CNN),("outage_empty",CNN),("normal",FUSED)):
        kept = seq[seq.phase.eq(phase)]
        expected = d[d.model.eq(compare_arm)].set_index("date").reindex(kept.index)
        np.testing.assert_array_equal(kept[["spatial_nll_sum","expected_count"]],expected[["spatial_nll_sum","expected_count"]])
    return result


def pauses(folder):
    d = pd.read_csv(folder/"blind_daily.csv")
    pause = d[d.arm.eq("plan_stop") & d.phase.eq("planned_pause")]
    assert len(pause)==14
    rows = []
    for model,field in (("stat","prob_any_cd"),("cnn","cnn_prob_any")):
        for arm in ("plan_nominal","plan_stop"):
            score = d[d.arm.eq(arm)&d.date.isin(pause.date)][field]
            rows.append({"model":model,"arm":arm,"days":len(score),"first":pause.date.min(),"last":pause.date.max(),
                         "mean_prob_any":score.mean(),"min_prob_any":score.min(),"max_prob_any":score.max()})
    return rows


def zero_advance(site, folder):
    """Retrospective stratification by the actual advance report, after the issue forecast is frozen."""
    d = pd.read_csv(folder/"daily_scores.csv")
    raw = _daily_advances(site).reindex(site.dates).astype(float)
    if (raw.dropna()<0).any():
        raise ValueError("Invalid archived advance")
    raw.index = pd.to_datetime(raw.index)
    raw = raw.asfreq("D")
    seven = raw.rolling(7,min_periods=7).sum()
    table = []
    for arm in (STAT,POOL,CNN,FUSED):
        g = d[d.model.eq(arm)].copy()
        dates = pd.to_datetime(g.date)
        current = raw.reindex(dates).to_numpy()
        week = seven.reindex(dates).to_numpy()
        for state,mask in (("reported_zero_today",current==0),("seven_reported_zeros_through_today",week==0),
                           ("reported_positive_today",current>0),("advance_unavailable_today",~np.isfinite(current))):
            sub = g[mask]
            table.append({"site":site.name,"model":arm,"state":state,"days":len(sub),"events":int(sub.events.sum()),
                          "positive_days":int((sub.events>0).sum()),"observed_any":(sub.events>0).mean(),
                          "mean_predicted_any":sub.prob_any.mean(),"observed_mean_count":sub.events.mean(),
                          "expected_mean_count":sub.expected_count.mean(),"brier":sub.count_brier.mean()})
    return table


def validate_weights():
    sites = load_all()
    rows = []
    for root in (OUTPUT,OUTPUT/"scale_loss"):
        for file in sorted((root/"folds").glob("*/*.json")):
            m = read_json(file)
            cutoff = m["exclusive_cutoff"]
            for n,v in m["sources"].items():
                dates = sites[n].dates
                mask = sites[n].eligible & (dates < cutoff) if cutoff else sites[n].eligible
                assert n!=m["site"] and digest(mask)==v["sha256_mask"]
                cv = m["source_validation"][n]
                assert (np.datetime64(cv["val_first"])-np.datetime64(cv["train_last"])).astype(int)>8
            for name in m["seed_files"]:
                path = OUTPUT/m["weights"]/name
                obj = torch.load(path,map_location="cpu",weights_only=True)
                assert obj["sources"]==m["sources"] and obj["held_out"]==m["site"]
                rows.append({"loss":"native" if root==OUTPUT else "multiscale","scope":m["scope"],"site":m["site"],"seed":obj["seed"],
                             "base_epochs":obj["base_epochs"],"history_epochs":obj.get("update_epochs",0),
                             "file_hash":sha256(path.read_bytes()).hexdigest(),"source_faces":" ".join(m["sources"]),"cutoff":cutoff})
    return pd.DataFrame(rows)


def export_check():
    solo = OUTPUT/"standalone_blind_7304.npz"
    with np.load(solo,allow_pickle=False) as s:
        assert not ({"observed_xy","event_id","event_day"} & set(s.files))
        ref = OUTPUT/"cold"/"prelaunch_forward"/"7304"/"cases"/(str(s["date"])+".npz")
        worst_mu = worst_p = worst_q = 0.
        with np.load(ref,allow_pickle=False) as v:
            for k in (key for key in s.files if key.startswith(("stat_","cnn_"))):
                atol = 3e-6 if k.endswith(("_mu","_prob_any")) else 2e-8
                np.testing.assert_allclose(s[k],v[k],atol=atol,rtol=1e-5)
                delta = float(np.max(np.abs(s[k]-v[k])))
                if k.endswith("_p"):
                    worst_p=max(worst_p,delta)
                elif k.endswith("_mu"):
                    worst_mu=max(worst_mu,delta)
                elif k.endswith("_prob_any_xy"):
                    worst_q=max(worst_q,delta)
        return {"date":str(s["date"]),"site":str(s["site"]),"maximum_abs_cell_mass_error":worst_p,
                "maximum_abs_expected_count_error":worst_mu,"maximum_abs_cell_occurrence_error":worst_q,"target_events_supplied":False}


def check_cases(mode,folder):
    fields = 0
    archives = sorted((folder/"cases").glob("*.npz"))
    for file in archives:
        with np.load(file,allow_pickle=False) as data:
            for key in (k[:-2] for k in data.files if k.endswith("_p")):
                p,q,mu = data[key+"_p"],data[key+"_prob_any_xy"],float(data[key+"_mu"])
                assert p.min()>0 and np.isfinite(q).all() and np.all((q>=0)&(q<=1))
                np.testing.assert_allclose(p.sum(dtype=float),1,rtol=0,atol=4e-6)
                if key.endswith("_plan_mix"):
                    kind = key.split("_")[0]
                    expected = sum(w*data[f"{kind}_{arm}_prob_any_xy"] for w,arm in zip(MIX_WEIGHTS,PLAN_ARMS))
                else:
                    expected = -np.expm1(-mu*p)
                np.testing.assert_allclose(q,expected,rtol=2e-6,atol=1e-10)
                fields += 1
            if mode=="rolling" and "cnn_none_p" in data:
                for suffix in ("_mu","_p","_prob_any_xy"):
                    np.testing.assert_array_equal(data["cnn_none"+suffix],data[CNN+suffix])
    return len(archives),fields


def assemble():
    ASSESS.mkdir(exist_ok=True)
    summary,pairs,seeds,shape,scale,outages,stops,resid,forms,recorded = [],[],[],[],[],[],[],[],[],[]
    sites = load_all()
    case_audit = []
    for mode,scope,n,folder in directories(OUTPUT):
        labels = {"mode":mode,"scope":scope,"site":n}
        def read(name):
            return pd.read_csv(folder/(name+".csv")).assign(**labels)
        summary.append(read("summary"))
        pairs.append(read("paired_14d"))
        seeds.append(read("seed_scores"))
        resid.append(read("residual_scores"))
        form = read("morphology")
        metrics = ["hpd5_robust_components","hpd5_axis_ratio","hpd5_solidity","hpd5_touches_grid_edge"]
        forms.append(form.groupby(["mode","scope","site","model"],as_index=False)[metrics].median())
        if mode=="rolling":
            outages.extend({**labels,**row} for row in rolling_lifecycle(folder))
            if scope=="whole_face":
                recorded.extend(zero_advance(sites[n],folder))
        else:
            shape.extend({**labels,**row} for row in shape_control(folder))
            stops.extend({**labels,**row} for row in pauses(folder))
        alt = OUTPUT/"scale_loss"/mode/scope/n
        assert (alt/"verified.json").is_file()
        scale.extend({**labels,**row} for row in loss_contrasts(folder,alt,mode))
        snapshots,fields = check_cases(mode,folder)
        case_audit.append({**labels,"snapshots":snapshots,"forecast_fields":fields})
    assert len(summary)==13
    for name,data in (("all_metrics",pd.concat(summary)),("all_paired",pd.concat(pairs)),("seeds",pd.concat(seeds)),
                      ("residuals",pd.concat(resid)),("fixed_rates_shape",pd.DataFrame(shape)),("multiscale_comparison",pd.DataFrame(scale)),
                      ("lifecycle",pd.DataFrame(outages)),("planned_pause",pd.DataFrame(stops)),("recorded_advance_states",pd.DataFrame(recorded)),
                      ("map_morphology",pd.concat(forms)),("weights_verified",validate_weights()),("case_integrity",pd.DataFrame(case_audit))):
        data.to_csv(ASSESS/(name+".csv"),index=False)
    write_json(ASSESS/"standalone_verification.json",export_check())


if __name__=="__main__":
    assemble()
