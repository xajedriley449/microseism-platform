"""Compare pure CNN and frozen statistical forecasts on identical unopened-face scenarios."""

from argparse import ArgumentParser
from hashlib import sha256
from math import lgamma

import numpy as np
import pandas as pd
from scipy.special import logsumexp
import torch

from eval_pooled_rolling import mid_window, quantiles
from forecast_pooled_cold import PureForecast
from pooled_spatial_data import COLD, OUTPUT, SEEDS, read_json, write_json
from pooled_spatial_scores import Observations, ScoreBook
from run_cold_start import MIX, MIX_WEIGHTS, NOMINAL, PLAN_ARMS, STATIC, score_packet
from run_engineering_additive import load_all
from run_pooled_spatial import setup


def exact_mixture(fields, means, cells):
    """Mix component probabilities, including the marked Poisson likelihood for a single scenario per day."""
    mu = np.array([means[a] for a in PLAN_ARMS])
    n = len(cells)
    count_loss = mu - n*np.log(mu) + lgamma(1+n)
    cell_factorial = sum(lgamma(1+int(v)) for v in np.unique(cells,axis=0,return_counts=True)[1])
    loc_loss = np.array([-np.log(fields[a][tuple(cells.T)].astype(float)/fields[a].sum(dtype=float)).sum() for a in PLAN_ARMS])
    joint_loss = mu - n*np.log(mu) + loc_loss + cell_factorial
    any_event = float(MIX_WEIGHTS @ -np.expm1(-mu))
    return {"count_nll":float(-logsumexp(np.log(MIX_WEIGHTS)-count_loss)),"prob_any":any_event,
            "count_brier":(any_event-(n>0))**2,"joint_nll":float(-logsumexp(np.log(MIX_WEIGHTS)-joint_loss))}


def check_archive(out, old):
    fresh = pd.read_csv(out/"event_scores.csv",dtype={"event_id":str})
    previous = pd.read_csv(old/"event_scores.csv",dtype={"event_id":str}).query("cohort=='all_eligible'")
    keys = ["date","event_id","ix","iy"]
    for arm in (STATIC,*PLAN_ARMS,MIX):
        a = fresh[fresh.model.eq("stat_"+arm)].set_index(keys).sort_index()
        b = previous[previous.model.eq(arm)].set_index(keys).sort_index()
        pd.testing.assert_index_equal(a.index,b.index)
        np.testing.assert_allclose(a[["mass_nll","hit_5"]],b[["mass_nll","hit_5"]],rtol=2e-7,atol=1e-8)
    days = pd.read_csv(out/"daily_scores.csv").query("model=='stat_plan_mix'").set_index("date").sort_index()
    original = pd.read_csv(old/"forecast_daily.csv").query("arm=='plan_mix' and score_eligible").set_index("date").sort_index()
    pd.testing.assert_index_equal(days.index,original.index)
    np.testing.assert_allclose(days[["expected_count","count_nll","count_brier"]],original[["expected_count","count_nll_exact","any_brier_exact"]],rtol=1e-7,atol=1e-8)
    return {"dates":len(days),"events":len(a),"statistical_fields_compared":6}


def freeze_rates(forecaster, original, output):
    frozen = pd.read_csv(original/"frozen_plan_daily.csv")
    frames = []
    neural = forecaster.all_daily_rates()
    mu = np.stack([neural[a] for a in PLAN_ARMS])
    for arm in (STATIC,*PLAN_ARMS,MIX):
        part = frozen[frozen.arm.eq(arm)][["date","arm","lead_day","phase","planned_front_x_m","planned_advance_m",
                                           "expected_count","prob_any_cd"]].reset_index(drop=True)
        np.testing.assert_array_equal(part.date.to_numpy(),forecaster.site.dates)
        part["cnn_expected_count"] = MIX_WEIGHTS @ mu if arm==MIX else neural[arm]
        part["cnn_prob_any"] = MIX_WEIGHTS @ -np.expm1(-mu) if arm==MIX else -np.expm1(-neural[arm])
        frames.append(part)
    result = pd.concat(frames,ignore_index=True)
    result.to_csv(output/"blind_daily.csv",index=False)
    return {a:f.phase.to_numpy() for a,f in result.groupby("arm",sort=False)}


def seed_rows(book, forecaster, day, date, cells):
    component = {a:forecaster.event_values(a,day,cells) for a in PLAN_ARMS}
    means = np.stack([v[1] for v in component.values()])
    rates = MIX_WEIGHTS @ means
    pmix = sum(w*v[1][:,None]*v[0] for w,v in zip(MIX_WEIGHTS,component.values()))/rates[:,None]
    for a in (NOMINAL,MIX):
        values,mu = (pmix,rates) if a==MIX else component[a]
        n = len(cells)
        for i,seed in enumerate(SEEDS):
            any_event = float(MIX_WEIGHTS @ -np.expm1(-means[:,i])) if a==MIX else -np.expm1(-mu[i])
            ll = (float(-logsumexp(np.log(MIX_WEIGHTS)-means[:,i]+n*np.log(means[:,i]))+lgamma(1+n)) if a==MIX
                  else mu[i]-n*np.log(mu[i])+lgamma(1+n))
            book.seeds.append({"date":date,"model":"cnn_"+a,"seed":seed,"availability":"","events":n,
                               "spatial_nll_sum":-np.log(values[i]).sum(),"count_nll":ll,"brier":(any_event-(n>0))**2})


def score(scope, name, device, site_loader):
    old = COLD/("whole_face" if scope=="whole_face" else "strict_forward")/name
    out = OUTPUT/"cold"/scope/name
    out.mkdir(parents=True,exist_ok=True)
    fit = read_json(OUTPUT/"folds"/scope/f"{name}.json")
    weights = OUTPUT/fit["weights"]
    archive = old/"frozen_forecast.npz"
    manifest = read_json(old/"freeze_manifest.json")
    if set(manifest["sources"])!=set(fit["sources"]):
        raise ValueError("Statistical and neural fits have different sources")
    for n,s in manifest["sources"].items():
        if any(fit["sources"][n][key]!=value for key,value in s.items()):
            raise ValueError("Statistical and neural fits have different source days")
    pred = PureForecast(archive,weights,device)
    phases = freeze_rates(pred,old,out)
    write_json(out/"frozen.json",{"site":name,"archive":str(archive),"archive_sha256":sha256(archive.read_bytes()).hexdigest(),
               "weights":{f:sha256((weights/f).read_bytes()).hexdigest() for f in fit["seed_files"]},
               "scope":scope,"sources":fit["sources"],"threshold_j":pred.threshold_j,"launch":pred.launch,
               "complete_calendar_days":len(pred.site.dates),"unique_engineering_states":len(pred.representative)})

    site = site_loader()[name]
    packet,dropped = score_packet(site,pred.site.edges)
    obs = Observations(packet)
    days = pred.site.dates
    raw = pd.Index(site.dates).get_indexer(days)
    eligible = np.flatnonzero((raw>=0) & site.eligible[raw.clip(min=0)])
    check = pd.read_csv(old/"forecast_daily.csv").query("arm=='plan_nominal'").set_index("date").reindex(days)
    np.testing.assert_array_equal(eligible,np.flatnonzero(check.score_eligible))
    matched = check.match_observed_front.to_numpy(dtype=bool)
    book = ScoreBook(name,packet.edges,out)
    samples = set(eligible[np.rint(np.linspace(0,len(eligible)-1,25)).astype(int)])
    cases = quantiles(eligible)
    window = mid_window(days,eligible)
    keys = [f"{model}_{arm}" for model in ("stat","cnn") for arm in (STATIC,NOMINAL,MIX)]
    window_maps = {key:np.zeros_like(book.area) for key in keys}
    lead = (days.astype("datetime64[D]")-np.datetime64(pred.launch)).astype(int)
    horizon = (30,90,180,365)
    cumulative = {k:np.zeros((len(horizon),*book.area.shape)) for k in ("stat_plan_mix","cnn_plan_mix")}
    limits = np.asarray(horizon)
    (out/"cases").mkdir(exist_ok=True)
    eligible_set = set(eligible)
    for day in np.union1d(eligible,np.flatnonzero((lead>=0)&(lead<max(horizon)))):
        date = str(days[day])
        fields,means = pred.fields(day)
        if 0<=lead[day]<max(horizon):
            for model in ("stat","cnn"):
                cumulative[f"{model}_plan_mix"][limits>lead[day]] += means[model][MIX]*fields[model][MIX]
        if day not in eligible_set:
            continue
        cells,ids = obs.at(raw[day])
        seed_rows(book,pred,day,date,cells)
        for model,group in fields.items():
            for arm,mass in group.items():
                key,mu = f"{model}_{arm}",means[model][arm]
                exact = exact_mixture(group,means[model],cells) if arm==MIX else None
                book.score(key,date,mass,mu,cells,ids,front=bool(matched[day]),phase=str(phases[arm][day]),
                           residual=key in keys,morphological=key in keys and day in samples,exact=exact)
                if window[day] and key in window_maps:
                    window_maps[key] += mu*mass
        if day in cases:
            np.savez_compressed(out/"cases"/f"{date}.npz",**pred.packet(day),observed_xy=obs.xy[obs.days==raw[day]])
    central = eligible[window[eligible]]
    np.savez_compressed(out/"calendar_28d.npz",x_edges=packet.edges[0],y_edges=packet.edges[1],dates=days[central].astype(str),
                        observed_xy=obs.xy[np.isin(obs.days,raw[central])],front_segments=pred.grids[NOMINAL].ends[central],
                        outline_segments=pred.geometry.overlays["outline_segments"],**window_maps)
    np.savez_compressed(out/"cumulative_expected.npz",x_edges=packet.edges[0],y_edges=packet.edges[1],horizons=limits,
                        **{k:v.astype(np.float32) for k,v in cumulative.items()})
    summary = book.finish("cold")
    checked = check_archive(out,old)
    write_json(out/"verified.json",{"site":name,"eligible_days":len(eligible),"matched_front_days":int(matched.sum()),
               "events_outside_design_grid":dropped,"matched_archived_scores":checked,"case_dates":sorted(str(days[i]) for i in cases)})
    print(f"{scope} {name} blind complete",flush=True)
    print(summary.query("cohort=='all_eligible' and model in @keys")[["model","events","mass_nll","hit_5"]].to_string(index=False),flush=True)
    pred.at_state.cache_clear()


def main():
    from functools import lru_cache
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--targets",nargs="+")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    setup()
    sites = lru_cache(maxsize=1)(load_all)
    for scope in ("whole_face","prelaunch_forward"):
        for manifest in sorted((OUTPUT/"folds"/scope).glob("*.json")):
            if args.targets and manifest.stem not in args.targets:
                continue
            score(scope,manifest.stem,args.device,sites)


if __name__=="__main__":
    main()
