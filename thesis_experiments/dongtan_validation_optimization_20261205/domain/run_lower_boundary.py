"""Audit fixed grid versus catalogue flags and test a D−2 overflow probability."""

import argparse
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROJECT=ROOT/"chazhi_6306_new6"
DEEP=ROOT/"dongtan_deep_experiments_20261205"
sys.path.insert(0,str(DEEP/"cross_view"))
from paired_effects import paired_interval


def histories(domain,sequence):
    days=pd.date_range(domain["day"].min(),domain["day"].max())
    tall=domain.groupby("day")[["high","high_overflow","low","low_overflow"]].sum().reindex(days,fill_value=0)
    values=tall.shift(2,fill_value=0).rolling(sequence-1,min_periods=1).sum()
    values.index.name="day"
    return values.add_suffix(f"_{sequence}").reset_index()


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((PROJECT/"config/domain.json").read_text(encoding="utf-8"))
    orig=pd.read_csv(PROJECT/"data/source/events_local.csv")
    ext=pd.read_csv(PROJECT/"results/6306_frozen_temporal_extension_v1/extension_events_local.csv")
    data=pd.concat([orig,ext],ignore_index=True)
    data["day"]=pd.to_datetime(data["timestamp"].str[:10])
    assert not data["event_id"].duplicated().any()
    z0,z1=cfg["z_min_m"],cfg["z_max_m"]
    xy=data["local_x_m"].between(cfg["x_min_m"],cfg["x_max_m"])&data["local_y_m"].between(cfg["y_min_m"],cfg["y_max_m"])
    data["exact_grid"]=xy&data["z_m"].between(z0,z1)
    data["phase"]=np.select([data["day"].lt("2022-01-01"),data["day"].lt("2023-01-01"),data["day"].lt("2024-01-19")],
                              ["train","validation","evaluation"],default="extension")
    data["C+D"]=data["energy_j"].ge(10_000)
    data["D"]=data["energy_j"].ge(100_000)
    data["straddles_source_flag"]=data["exact_grid"].ne(data["in_study_domain"])
    mismatch=data.loc[data["straddles_source_flag"]&data["C+D"],
        ["event_id","source_row","day","phase","energy_j","z_m","local_x_m","local_y_m","exact_grid","in_study_domain"]]
    mismatch.to_csv(out/"flag_discrepancies.csv",index=False)
    summary=[]
    for extra in (0,15,30,60,100):
        support=data.loc[xy&data["z_m"].between(z0-extra,z1)]
        for phase,rows in support.groupby("phase"):
            for group in ("C+D","D"):
                cases=rows.loc[rows[group]]
                summary.append({"downward_padding_m":extra,"phase":phase,"group":group,"events":len(cases),
                                "outside_original":int((~cases["exact_grid"]).sum())})
    pd.DataFrame(summary).to_csv(out/"eligibility_sensitivity.csv",index=False)
    canonical=pd.read_csv(PROJECT/"results/new6_spatial_aligned_final_v1/canonical_event_keys.csv")
    strict=data.loc[data["phase"].isin(["validation","evaluation"])&data["exact_grid"]&data["C+D"]]
    assert set(canonical["event_id"])==set(strict["event_id"])

    broad=data.loc[xy&data["z_m"].between(z0-60,z1)&data["energy_j"].ge(100)].copy()
    broad["high"]=broad["C+D"]
    broad["high_overflow"]=broad["high"]&~broad["exact_grid"]
    broad["low"]=~broad["high"]
    broad["low_overflow"]=broad["low"]&~broad["exact_grid"]
    target=broad.loc[broad["high"]].merge(histories(broad,60),on="day",validate="many_to_one")
    target=target.merge(histories(broad,120),on="day",validate="many_to_one")
    first=target["phase"].eq("train").to_numpy()
    val=target["phase"].eq("validation").to_numpy()
    actual=target["high_overflow"].to_numpy().astype(int)
    prior=(actual[first].sum()+0.5)/(first.sum()+1)
    values={"fixed":np.full(len(target),prior)}
    for window in (60,120):
        for strength in (20,60):
            values[f"recent_{window}d_{strength}"]=(target[f"high_overflow_{window}"].to_numpy()+prior*strength) / (
                target[f"high_{window}"].to_numpy()+strength)
    old_broad=broad.loc[broad["phase"].eq("train")]
    low_mean=(old_broad["low_overflow"].sum()+0.5)/(old_broad["low"].sum()+1)
    low_ratio=(target["low_overflow_60"].to_numpy()+low_mean*20)/(target["low_60"].to_numpy()+20)
    x=np.log(low_ratio/low_mean).clip(-2,2)

    def binary_loss(y,p):
        return -(y*np.log(p)+(1-y)*np.log1p(-p))

    fit=minimize(lambda b:binary_loss(actual[first],expit(b[0]+b[1]*x[first])).mean()+0.02*((b[0]-logit(prior))**2+b[1]**2),
                 np.array([logit(prior),0.0]),method="BFGS")
    assert fit.success
    values["low_energy_signal"]=expit(fit.x[0]+fit.x[1]*x)
    val_scores={model:float(binary_loss(actual[val],p[val]).mean()) for model,p in values.items()}
    chosen=min(val_scores,key=val_scores.get)
    (out/"frozen.json").write_text(json.dumps({"prior_from_pre_2022":prior,"models_tested":val_scores,"selected":chosen,
        "low_energy_coefficients":fit.x.tolist(),"earliest_history_day":2,"definition":"outside original below Z lower bound but within the shared XY and 60m lower extension, conditional on a recorded C+D event"},indent=2),encoding="utf-8")
    results=[]
    probabilities=[]
    for model,p in values.items():
        frame=target[["event_id","day","phase","high_overflow"]].assign(model=model,probability=p,
                    brier=(p-actual)**2,nll=binary_loss(actual,p),base_nll=binary_loss(actual,values["fixed"]))
        probabilities.append(frame)
        for phase, rows in frame.groupby("phase"):
            delta=rows["nll"]-rows["base_nll"]
            ci=paired_interval(rows["day"],delta)
            results.append({"model":model,"phase":phase,"events":len(rows),"overflow_events":int(rows["high_overflow"].sum()),
                            "mean_predicted_overflow":rows["probability"].mean(),"observed_overflow":rows["high_overflow"].mean(),
                            "nll":rows["nll"].mean(),"brier":rows["brier"].mean(),"delta_fixed":delta.mean(),"ci_lo":ci[0],"ci_hi":ci[1]})
    pd.concat(probabilities,ignore_index=True).to_csv(out/"boundary_event_scores.csv",index=False)
    table=pd.DataFrame(results)
    table.to_csv(out/"conditional_overflow_summary.csv",index=False)
    print(table.loc[table["model"].isin(["fixed",chosen])].to_string(index=False))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out",type=Path,required=True)
    options=args.parse_args()
    run(options.out.resolve())
