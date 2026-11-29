"""Run four-site next-day high-energy count/location experiments without writing to sources."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from count_attribution import count_forecasts
from fields import Fields, GROUPS
from site_data import HERE, HIGH_ENERGY, SITES, load_site
from spatial_attribution import (ARM_NAMES, MASKS, evaluate_spatial, exact_scores, fit_models,
                                 quadrature, shapley_by_observation)

OUTPUT = HERE / "results"
SOURCE_SITES = ("6306","1208")


def fit_count(field, data):
    dates = pd.to_datetime(data.date)
    return count_forecasts(data.filter(regex="^(hist_|mining_|route3_|surface_|trajectory_)"),
                           data.n_cd, data.split, dates=dates)


def empirical_count(field, day):
    past = field.day < day
    high = field.is_high[past]
    exposure = len(np.unique(field.day[past]))
    # Cold-start smoothing only. Uses no evaluation outcomes before their timestamps.
    return (high.sum()+0.5) / (exposure+30.0)


def fit_site(field):
    data = field.site.days.copy()
    features = pd.DataFrame([field.count_features(int(d)) for d in data.day])
    data = pd.concat([data.reset_index(drop=True),features],axis=1)
    train, valid = [], []
    source = data[data.n_cd.gt(0) & data.split.isin(["train","validation"])]
    for row in source.itertuples(index=False):
        day = field.build(row.day)
        if len(day.targets) != row.n_cd:
            raise ValueError("cohort and target data no longer align")
        record = quadrature(row.day,day,768,seed=6306 if field.site.name=="6306" else 1208)
        (train if row.split=="train" else valid).append(record)
    betas, hyperparameters = fit_models(train,valid,field.col_groups)
    print("fit",field.site.name,len(train),len(valid),flush=True)
    return (train,valid,data,betas,hyperparameters)


def evaluate(field, data, betas, mu):
    counts = []
    effects = []
    positions = []
    joint_rows = []
    dates, loss, density, hits = [], [], [], []
    coverage = []
    for row in data.itertuples(index=False):
        base_mu = float(mu.get(row.day, empirical_count(field,row.day)))
        count_loss = base_mu-row.n_cd*np.log(base_mu)+gammaln(row.n_cd+1)
        counts.append({"site":field.site.name,"date":row.date,
                       "n_cd":row.n_cd,"mu_fixed":base_mu,"count_nll_fixed":count_loss})
        joint = np.full(len(MASKS),count_loss)
        if row.n_cd:
            day = field.build(row.day)
            if len(day.targets)!=row.n_cd:
                raise ValueError("cohort and target event alignment mismatch")
            event_loss,density_loss,hit = exact_scores(day,betas,field.grid.volume)
            loss.append(event_loss)
            density.append(density_loss)
            hits.append(hit)
            dates.extend([row.day]*row.n_cd)
            pairs = shapley_by_observation(event_loss)
            joint += (event_loss.sum(axis=0) + gammaln(np.unique(day.targets,return_counts=True)[1]+1).sum()
                      - gammaln(row.n_cd+1))
            coverage.append({"site":field.site.name,"date":row.date,"n_cd":row.n_cd,**day.diagnostics})
            for i,loc in enumerate(day.targets):
                for m in MASKS:
                    positions.append({"site":field.site.name,"date":row.date,"event_on_day":i+1,
                                      "voxel_id":int(loc),"arm":ARM_NAMES[m],"mask":m,
                                      "mass_nll":event_loss[i,m],"density_nll":density_loss[i,m],
                                      "hit_1pct":int(hit[i,m,0]),"hit_2_5pct":int(hit[i,m,1]),
                                      "hit_10pct":int(hit[i,m,2])})
                effects.append({"site":field.site.name,"date":row.date,"event_on_day":i+1,
                                **dict(zip(GROUPS,pairs[i],strict=True))})
        for m in MASKS:
            joint_rows.append({"site":field.site.name,"date":row.date,"n_cd":row.n_cd,
                               "arm":ARM_NAMES[m],"mask":m,"joint_nll":joint[m]})
    scores,phi = evaluate_spatial(field.site.name,np.array(dates),np.concatenate(loss),
                                 np.concatenate(hits),np.concatenate(density))
    result = {"spatial_metrics":scores,"spatial_shapley":phi,"forecast_count_fixed":counts,
              "spatial_event_scores":positions,"spatial_event_shapley":effects,
              "joint_daily_scores":joint_rows,"environment_coverage":coverage}
    print("eval",field.site.name,len(data),len(dates),flush=True)
    return result


def save(site, items, directory):
    tar = directory / site
    tar.mkdir(parents=True,exist_ok=True)
    for name,obj in items.items():
        pd.DataFrame(obj).to_csv(tar / (name+".csv"),index=False)


def score_site(field, data, betas, mu, output, *, local):
    site = field.site.name
    save(site, evaluate(field, data, betas, mu), output)
    meta = {"site": site, "n_catalog_events_in_domain": len(field.site.events),
            "out_of_domain_target_in_catalog": field.site.n_outside_target,
            "grid_shape": field.grid.shape,
            "grid_edges": [(float(x[0]), float(x[-1])) for x in field.grid.edges],
            "cell_sizes_m": field.grid.steps.tolist(), "cell_volume_m3": field.grid.volume,
            "high_energy_threshold_j": field.site.threshold_j,
            "historical_natural_days": 9, "mining_lag_days": 2,
            "rock_slots": ["coal", "coarse_sandstone", "fine_sandstone", "siltstone", "mudstone", "other"],
            "spatial_fit": "site_train_and_validation" if local else "frozen_from_6306_1208",
            "count_fit": "site_train_and_validation" if local else "prior_catalog_empirical_rate"}
    if field.site.threshold_j == HIGH_ENERGY:
        meta["out_of_domain_cd_in_catalog"] = field.site.n_outside_target
    (output / site / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reuse-fit",action="store_true")
    parser.add_argument("--only",nargs="+",choices=SITES)
    parser.add_argument("--threshold-j", type=float, default=HIGH_ENERGY)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--zhaolou-mode", choices=("transfer", "local", "both"), default="transfer")
    args=parser.parse_args()
    threshold = args.threshold_j
    zhaolou_local = args.zhaolou_mode in ("local", "both")
    default_output = HERE / f"results_{threshold:g}"
    if threshold == HIGH_ENERGY:
        default_output = HERE / "results_10000_local" if zhaolou_local else OUTPUT
    output = args.output or default_output
    output.mkdir(parents=True, exist_ok=True)
    fit_names = SITES if zhaolou_local else SOURCE_SITES
    selected = args.only or SITES
    slots = {}
    if not args.reuse_fit:
        train,val = [],[]
        fitting_end_days = []
        for site in fit_names:
            field = Fields(load_site(site, threshold, zhaolou_local=zhaolou_local))
            t,v,data,beta,hyp = fit_site(field)
            if site in SOURCE_SITES:
                train.extend(t)
                val.extend(v)
                fitting_end_days.append(data.loc[data.split.isin(["train", "validation"]), "day"].max())
            counts=fit_count(field,data)
            raw = data[["day","date","split","n_cd"]].reset_index(drop=True)
            forecasts = pd.concat([raw, counts["mu"].reset_index(drop=True)],axis=1)
            save(site,{"fit_spatial":hyp,"count_metrics":counts["metrics"],
                       "count_shapley":counts["shapley"],"count_forecast":forecasts},output)
            slots[site]=beta
        if args.zhaolou_mode != "local":
            slots["transfer"],hyp=fit_models(train,val,field.col_groups)
            slots["transfer_fitting_end_day"] = np.array(max(fitting_end_days))
            pd.DataFrame(hyp).to_csv(output/"fit_transfer.csv",index=False)
        np.savez(output/"spatial_weights.npz",**slots)
    else:
        with np.load(output/"spatial_weights.npz") as archive:
            slots={key:archive[key] for key in archive.files}

    for site in selected:
        field = Fields(load_site(site, threshold, zhaolou_local=zhaolou_local))
        if site in fit_names:
            forecasts = pd.read_csv(output/site/"count_forecast.csv")
            data = field.site.days[field.site.days.split.eq("evaluation")]
            scored = forecasts.set_index("day").loc[data.day]
            np.testing.assert_array_equal(scored.n_cd, data.n_cd)
            score_site(field, data, slots[site], scored.baseline.to_dict(), output, local=True)
        if site not in SOURCE_SITES and args.zhaolou_mode != "local":
            if field.site.days.day.min() <= slots.get("transfer_fitting_end_day", -np.inf):
                raise ValueError("Transfer assessment overlaps source fitting dates")
            transfer_output = output / "transfer" if zhaolou_local else output
            score_site(field, field.site.days, slots["transfer"], {}, transfer_output, local=False)


if __name__=="__main__":
    main()
