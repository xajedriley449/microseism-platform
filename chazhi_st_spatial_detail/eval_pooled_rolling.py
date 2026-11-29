"""Rolling, paired availability and sequential monitoring-restart replays."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
import torch

from engineering_scenarios import scenario_table
from pooled_spatial_data import (CNN, FUSED, OUTAGE, OUTPUT, POOL, PREVIOUS, SEEDS, STAT, TWO,
                                 PooledGrid, historical_rates, read_json, statistical_predict, write_json)
from pooled_spatial_net import FaceData, load_networks, relative_density, retained, tensor
from pooled_spatial_scores import Observations, ScoreBook
from run_engineering_additive import load_all
from run_pooled_spatial import setup
from run_temporal_history import plot_packet


def quantiles(days):
    if not len(days):
        return set()
    return set(days[np.rint(np.array([.15,.50,.85])*(len(days)-1)).astype(int)])


def mid_window(dates, eligible):
    issue = np.asarray(dates, dtype="datetime64[D]")
    center = issue[eligible[len(eligible)//2]]
    return (issue >= center-np.timedelta64(14,"D")) & (issue < center+np.timedelta64(14,"D"))


def lifecycle(grid, eligible):
    dates = grid.dates.astype("datetime64[D]")
    start = dates[eligible[0]]
    outage = dates[eligible[len(eligible)//2]]
    resume = outage + np.timedelta64(14,"D")
    lag_dates = grid.input_dates
    allowed = (lag_dates >= start) & ((lag_dates < outage) | (lag_dates >= resume))
    phase = np.select([dates < start+np.timedelta64(2,"D"), dates < start+np.timedelta64(8,"D"),
                       (dates>=outage+np.timedelta64(2,"D")) & (dates < outage+np.timedelta64(8,"D")),
                       (dates>=outage+np.timedelta64(8,"D")) & (dates < resume+np.timedelta64(2,"D")),
                       (dates>=resume+np.timedelta64(2,"D")) & (dates < resume+np.timedelta64(8,"D"))],
                      ["no_history","warmup","outage_partial","outage_empty","recovery"], default="normal")
    return allowed, phase, {"monitor_start":str(start),"first_unavailable_observation":str(outage),
                            "first_restored_observation":str(resume),"assumed_report_lag_days":2}


@torch.inference_mode()
def predict_batch(scene, days, models, calendar):
    x, context = scene.planes[days],scene.context[days]
    pool = {}
    for mask in ("all7","last3","last1","older4","none","rollout"):
        keep = (tensor(calendar[days], scene.device, torch.bool) if mask=="rollout"
                else retained([mask]*len(days), scene.device))
        pool[mask] = scene.pooled(days, keep)
    results = {kind:[] for kind in ("base",*pool)}
    for base,update in models:
        scores,rate = base(x,context)
        base_ratio = relative_density(scores,scene.area)
        results["base"].append((base_ratio.cpu().numpy(),rate.exp().cpu().numpy()))
        for kind,(maps,h) in pool.items():
            delta,offset = update(x,context,maps,h)
            ratio = relative_density(scores+delta,scene.area)
            mean = (rate+offset).exp()
            absent = h[:,2:].sum(1)==0
            if not torch.equal(ratio[absent],base_ratio[absent]) or not torch.equal(mean[absent],rate.exp()[absent]):
                raise ValueError("Complete loss of history failed to recover the engineering forecast")
            results[kind].append((ratio.cpu().numpy(),mean.cpu().numpy()))
    return results


def render(layout, estimates, index):
    ratios = np.stack([r[index] for r,_ in estimates])
    means = np.array([v[index] for _,v in estimates],dtype=float)
    return layout.mass(ratios.mean(0, dtype=float)), float(means.mean())


def check_old(out, old):
    new = pd.read_csv(out/"daily_scores.csv")
    original = pd.read_csv(old/"daily_scores.csv").query("cohort=='all_eligible'")
    e = pd.read_csv(out/"event_scores.csv",dtype={"event_id":str})
    eo = pd.read_csv(old/"event_scores.csv",dtype={"event_id":str}).query("cohort=='all_eligible'")
    counts = {}
    for model,previous in ((STAT,"engineering"),(TWO,"h7_summary")):
        a = new[new.model.eq(model)].set_index("date").sort_index()
        b = original[original.model.eq(previous)].set_index("date").sort_index()
        pd.testing.assert_index_equal(a.index,b.index)
        np.testing.assert_allclose(a[["events","expected_count","spatial_nll_sum"]],b[["events","expected_count","spatial_nll_sum"]],rtol=2e-8,atol=1e-7)
        keys = ["date","event_id","ix","iy"]
        a,b = [df[df.model.eq(m)].set_index(keys).sort_index() for df,m in ((e,model),(eo,previous))]
        pd.testing.assert_index_equal(a.index,b.index)
        np.testing.assert_allclose(a[["mass_nll","hit_5"]],b[["mass_nll","hit_5"]],rtol=2e-8,atol=1e-7)
        counts[model] = len(a)
    return counts


def score(scope, scene, manifest):
    site, grid = scene.grid.site, scene.grid
    out = OUTPUT/"rolling"/scope/site.name
    fit_folder = OUTPUT/manifest["weights"]
    fit = read_json(fit_folder/"statistics.json")
    old = PREVIOUS/("whole_face" if scope=="whole_face" else "strict_forward")/site.name
    archived = read_json(old/"fit.json")
    beta = np.array(fit["beta"], dtype=np.float32)
    rate = historical_rates(archived, scenario_table(site))
    models = load_networks([fit_folder/f for f in manifest["seed_files"]],scene.device)
    obs = Observations(site)
    book = ScoreBook(site.name,site.edges,out)
    dates = np.flatnonzero(site.eligible)
    examples = quantiles(dates[grid.ready[dates] & grid.front_known[dates]])
    window = mid_window(grid.dates,dates)
    illustrations = set(dates[np.rint(np.linspace(0,len(dates)-1,25)).astype(int)])
    calendar,phases,clock = lifecycle(grid,dates)
    cases = out/"cases"
    cases.mkdir(exist_ok=True)
    window_maps = {k:np.zeros_like(grid.area) for k in (STAT,POOL,TWO,CNN,FUSED)}
    neural = {"base":CNN,"all7":FUSED,"last1":"cnn_last1","last3":"cnn_last3","older4":"cnn_older4",
              "none":"cnn_none","rollout":"cnn_rollout"}
    for start in range(0,len(dates),16):
        batch = dates[start:start+16]
        all_predictions = predict_batch(scene,batch,models,calendar)
        for j,day in enumerate(batch):
            date = str(grid.dates[day])
            cells,ids = obs.at(day)
            availability = "full" if grid.ready[day] else "partial" if grid.any_known[day] else "none"
            forecasts = statistical_predict(grid,day,beta,float(rate[day]),fit)
            for name,arm in neural.items():
                if availability!="full" and name not in ("base","all7","rollout"):
                    continue
                predictions = all_predictions[name]
                forecasts[arm] = render(scene.layout,predictions,j)
                if arm in (CNN,FUSED):
                    for seed,(ratios,means) in zip(SEEDS,predictions,strict=True):
                        field = scene.layout.mass(ratios[j]) if len(cells) else None
                        book.seed(arm,seed,date,field,float(means[j]),cells,availability)
            if "cnn_none" in forecasts:
                assert np.array_equal(forecasts["cnn_none"][0],forecasts[CNN][0]) and forecasts["cnn_none"][1]==forecasts[CNN][1]
            for arm,(mass,mu) in forecasts.items():
                book.score(arm,date,mass,mu,cells,ids,availability=availability,front=bool(grid.front_known[day]),phase=phases[day],
                           residual=arm in window_maps,morphological=arm in window_maps and day in illustrations)
                if window[day] and arm in window_maps:
                    window_maps[arm] += mass*mu
            if day in examples:
                packet = plot_packet(grid,day)
                for arm,(mass,mu) in forecasts.items():
                    packet[f"{arm}_p"],packet[f"{arm}_mu"] = mass,mu
                    packet[f"{arm}_prob_any_xy"] = -np.expm1(-mu*mass)
                np.savez_compressed(cases/f"{date}.npz", **packet)
    admitted_window = np.flatnonzero(window & site.eligible)
    chosen = np.isin(obs.days,admitted_window)
    np.savez_compressed(out/"calendar_28d.npz", x_edges=site.edges[0], y_edges=site.edges[1],
                        dates=grid.dates[admitted_window].astype(str),observed_xy=obs.xy[chosen],front_segments=grid.ends[admitted_window],
                        outline_segments=grid.geometry.overlays["outline_segments"],**window_maps)
    summary = book.finish("rolling")
    reproduced = check_old(out,old)
    write_json(out/"verified.json", {"scope":scope,"sources":manifest["sources"],"clock":clock,"case_dates":sorted(str(grid.dates[x]) for x in examples),
               "matched_archive_events":reproduced,"days_with_forced_empty_checked":int(grid.ready[dates].sum()),
               "exact_empty_gate_all_seeds":True,"date_permutation_checks":manifest["permutation_checks"],
               "finite_native_mass_checked_all_days":True})
    print(f"{scope} {site.name} scored", flush=True)
    print(summary.query("cohort=='full' and model in @window_maps")[["model","events","mass_nll","hit_5"]].to_string(index=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--targets",nargs="+")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    setup()
    for name,site in load_all().items():
        if args.targets and name not in args.targets:
            continue
        scene = FaceData(PooledGrid(site),args.device)
        for scope in ("whole_face","rolling_forward"):
            manifest = OUTPUT/"folds"/scope/f"{name}.json"
            if manifest.exists():
                score(scope,scene,read_json(manifest))
        del scene


if __name__=="__main__":
    main()
