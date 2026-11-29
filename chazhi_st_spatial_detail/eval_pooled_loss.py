"""Evaluate the separately specified multiscale training-loss sensitivity on the same folds."""

from argparse import ArgumentParser
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from eval_pooled_cold import exact_mixture, seed_rows
from eval_pooled_rolling import quantiles, render
from forecast_pooled_cold import PureForecast
from pooled_spatial_data import CNN, FUSED, COLD, OUTPUT, SEEDS, PooledGrid, read_json, write_json
from pooled_spatial_net import FaceData, load_networks, relative_density, retained
from pooled_spatial_scores import Observations, ScoreBook
from run_cold_start import MIX, MIX_WEIGHTS, NOMINAL, PLAN_ARMS, mixed_mass, score_packet
from run_engineering_additive import load_all
from run_pooled_spatial import setup


ROOT = OUTPUT/"scale_loss"


@torch.inference_mode()
def rolling(scene, scope, fit):
    site = scene.grid.site
    files = [OUTPUT/fit["weights"]/f for f in fit["seed_files"]]
    models = load_networks(files,scene.device)
    out = ROOT/"rolling"/scope/site.name
    book = ScoreBook(site.name,site.edges,out)
    obs = Observations(site)
    dates = np.flatnonzero(site.eligible)
    examples = quantiles(dates[scene.grid.ready[dates] & scene.grid.front_known[dates]])
    for start in range(0,len(dates),16):
        batch = dates[start:start+16]
        x,h = scene.planes[batch],scene.context[batch]
        density,context = scene.pooled(batch,retained(["all7"]*len(batch),scene.device))
        forecasts = {CNN:[],FUSED:[]}
        for base,update in models:
            logit,rate = base(x,h)
            delta,offset = update(x,h,density,context)
            for k,l,m in ((CNN,logit,rate),(FUSED,logit+delta,rate+offset)):
                forecasts[k].append((relative_density(l,scene.area).cpu().numpy(),m.exp().cpu().numpy()))
        for j,day in enumerate(batch):
            cells,ids = obs.at(day)
            group = "full" if scene.grid.ready[day] else "partial" if scene.grid.any_known[day] else "none"
            for arm,estimates in forecasts.items():
                p,mu = render(scene.layout,estimates,j)
                book.score(arm,str(site.dates[day]),p,mu,cells,ids,availability=group,residual=True,morphological=day in examples)
                for seed,(r,v) in zip(SEEDS,estimates,strict=True):
                    single = scene.layout.mass(r[j]) if len(cells) else None
                    book.seed(arm,seed,str(site.dates[day]),single,float(v[j]),cells,group)
    book.finish("rolling")
    check_pairs(out,OUTPUT/"rolling"/scope/site.name)


def cold(site, scope, fit, device):
    old = COLD/("whole_face" if scope=="whole_face" else "strict_forward")/site.name
    out = ROOT/"cold"/scope/site.name
    pred = PureForecast(old/"frozen_forecast.npz",OUTPUT/fit["weights"],device)
    packet,dropped = score_packet(site,pred.site.edges)
    assert dropped==0
    obs = Observations(packet)
    book = ScoreBook(site.name,packet.edges,out)
    raw = pd.Index(site.dates).get_indexer(pred.site.dates)
    days = np.flatnonzero((raw>=0)&site.eligible[raw.clip(min=0)])
    calendar = pd.read_csv(old/"forecast_daily.csv").query("arm=='plan_nominal'").set_index("date")
    matched = calendar.reindex(pred.site.dates).match_observed_front.to_numpy(dtype=bool)
    examples = quantiles(days)

    @lru_cache(maxsize=24)
    def mean_field(index):
        return pred.layout.mass(pred.node[index].mean(axis=0,dtype=float))

    for day in days:
        date = str(pred.site.dates[day])
        cells,ids = obs.at(raw[day])
        fields = {a:mean_field(pred.index[a][day]) for a in PLAN_ARMS}
        means = {a:pred.mean[pred.index[a][day]].mean() for a in PLAN_ARMS}
        fields[MIX] = mixed_mass(fields,list(means.values()))
        means[MIX] = float(MIX_WEIGHTS @ list(means.values()))
        seed_rows(book,pred,day,date,cells)
        for arm in (NOMINAL,MIX):
            exact = exact_mixture(fields,means,cells) if arm==MIX else None
            book.score("cnn_"+arm,date,fields[arm],means[arm],cells,ids,front=bool(matched[day]),residual=True,
                       morphological=day in examples,exact=exact)
    book.finish("cold")
    check_pairs(out,OUTPUT/"cold"/scope/site.name)


def check_pairs(out, native):
    d = pd.read_csv(out/"daily_scores.csv")
    old = pd.read_csv(native/"daily_scores.csv")
    e = pd.read_csv(out/"event_scores.csv",dtype={"event_id":str})
    ref = pd.read_csv(native/"event_scores.csv",dtype={"event_id":str})
    for current,original,keys in ((d,old,["model","date","events"]),(e,ref,["model","date","event_id","ix","iy"])):
        a = current[keys].sort_values(keys).reset_index(drop=True)
        b = original.loc[original.model.isin(current.model.unique()),keys].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b)
    write_json(out/"verified.json",{"matched_day_model_keys":len(d),"matched_event_model_keys":len(e),
                                    "native_comparator":str(native)})
    print(f"loss sensitivity {out.relative_to(ROOT)} scored",flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["rolling","cold"])
    parser.add_argument("--targets",nargs="+")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    setup()
    for name,site in load_all().items():
        if args.targets and name not in args.targets:
            continue
        if args.mode=="rolling":
            scene = FaceData(PooledGrid(site),args.device)
        for scope in ("whole_face","rolling_forward" if args.mode=="rolling" else "prelaunch_forward"):
            m = ROOT/"folds"/scope/f"{name}.json"
            if not m.is_file():
                continue
            if args.mode=="rolling":
                rolling(scene,scope,read_json(m))
            else:
                cold(site,scope,read_json(m),args.device)
        if args.mode=="rolling":
            del scene


if __name__=="__main__":
    main()
