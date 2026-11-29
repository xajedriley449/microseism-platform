"""Frozen cross-site count modifiers for the two rare-event response catalogues."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from count_attribution import ENVIRONMENT_GROUPS, _group_shapley, count_forecasts, poisson_nll
from fields import Fields
from run_experiment import OUTPUT, empirical_count
from site_data import HIGH_ENERGY, load_site
from spatial_attribution import intervals


def collect(site, source, threshold_j):
    field = Fields(load_site(site, threshold_j))
    rows = field.site.days.copy()
    if source:
        rows = rows[rows.split.isin(["train","validation"])]
    rows = rows.reset_index(drop=True)
    x = pd.DataFrame([field.count_features(int(d)) for d in rows.day])
    rows["site"] = site
    if not source:
        rows["split"] = "evaluation"
        rows["mu_local"] = [empirical_count(field,d) for d in rows.day]
    return rows, x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold-j", type=float, default=HIGH_ENERGY)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (OUTPUT if args.threshold_j == HIGH_ENERGY
                             else OUTPUT.with_name(f"results_{args.threshold_j:g}") / "transfer")
    names = ("6306","1208","7303","7304")
    inputs = [collect(s,i<2,args.threshold_j) for i,s in enumerate(names)]
    row = pd.concat([x[0] for x in inputs],ignore_index=True)
    x = pd.concat([x[1] for x in inputs],ignore_index=True)
    if row.loc[row.split.ne("evaluation"), "day"].max() >= row.loc[row.split.eq("evaluation"), "day"].min():
        raise ValueError("Transfer assessment overlaps source fitting dates")
    model = count_forecasts(x,row.n_cd,row.split,bootstrap_replicates=100)
    arms = model["mu"].columns
    for site in names[2:]:
        keep = row.site==site
        meta = row[keep].reset_index(drop=True)
        raw = model["mu"].loc[keep].reset_index(drop=True)
        ratio = np.clip(raw.to_numpy()/raw[["baseline"]].to_numpy(),0.25,4.0)
        mu = ratio*meta[["mu_local"]].to_numpy()
        actual = meta[["n_cd"]].to_numpy()

        loss = poisson_nll(actual,mu)
        gain = loss[:,[0]]-loss
        a,b = intervals(gain,meta.day.to_numpy())
        phi = _group_shapley(loss)
        low,high=intervals(phi,meta.day.to_numpy())
        directory = output/site
        directory.mkdir(parents=True, exist_ok=True)
        rows = [{"site":site,"arm":arm,"mask":i,"days":len(meta),
                 "events":int(actual.sum()),"nll":loss[:,i].mean(),
                 "mae":np.abs(mu[:,i]-actual[:,0]).mean(),
                 "nll_gain":gain[:,i].mean(),"gain_ci_low":a[i],"gain_ci_high":b[i]}
                for i,arm in enumerate(arms)]
        pd.DataFrame(rows).to_csv(directory/"count_transfer_metrics.csv",index=False)
        pd.DataFrame({"group":ENVIRONMENT_GROUPS,"shapley_nll_gain":phi.mean(axis=0),
                      "gain_ci_low":low,"gain_ci_high":high}).to_csv(
                          directory/"count_transfer_shapley.csv",index=False)
        pd.concat([meta[["date","n_cd"]],pd.DataFrame(mu,columns=arms)],axis=1).to_csv(
            directory/"count_transfer_forecasts.csv",index=False)
        print(site,len(meta),int(actual.sum()),rows[0]["nll"],rows[-1]["nll"])

if __name__=="__main__":
    main()

