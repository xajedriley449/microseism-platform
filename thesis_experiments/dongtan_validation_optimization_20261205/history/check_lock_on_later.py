"""Replay the corrected 2022 cutoff on independent no-mining predictions."""

from pathlib import Path
import json

import pandas as pd
import numpy as np

from run_prequential_gate import paired_interval


HERE=Path(__file__).resolve().parent


def run():
    locked=json.loads((HERE/"exact_grid_selection/locked.json").read_text(encoding="utf-8"))
    assert (locked["rule"],locked["scale"],locked["cap"]) == ("threshold",1,1.0)
    source=pd.read_csv(HERE.parent/"independent/results/event_scores.csv",parse_dates=["day","asof_day"])
    assert (source["asof_day"]<=source["day"]-pd.Timedelta(days=2)).all()
    names={"no_mining_plus_CD":"high_only","no_mining_plus_multienergy":"multi_only",
           "no_mining_plus_gentle_mixture":"gentle"}
    branches=source.loc[source["model"].isin(names)].assign(policy=lambda s:s["model"].map(names))
    keys=["event_id","day","energy_j","history_cd"]
    high=branches.loc[branches["policy"].eq("high_only")].set_index(keys).sort_index()
    multi=branches.loc[branches["policy"].eq("multi_only")].set_index(keys).sort_index()
    gentle=branches.loc[branches["policy"].eq("gentle")].set_index(keys).sort_index()
    assert high.index.equals(multi.index) and high.index.equals(gentle.index) and len(high)==60
    n=high.index.get_level_values("history_cd").to_numpy()
    w=1.5/(n+3)
    reconstructed=-np.logaddexp(np.log1p(-w)-high["xyz_nll"],np.log(w)-multi["xyz_nll"])
    np.testing.assert_allclose(reconstructed,gentle["xyz_nll"],atol=1e-10,rtol=0)
    switch=high.copy()
    columns=["xyz_nll","hit1","hit5"]
    switch.loc[n<=locked["scale"],columns]=multi.loc[n<=locked["scale"],columns]
    branches=pd.concat([branches,switch.assign(policy="exact_2022_threshold").reset_index()])
    paired=branches.merge(high[["xyz_nll"]].rename(columns={"xyz_nll":"high_only_nll"}).reset_index(),on=keys,validate="many_to_one")
    paired["delta"]=paired["xyz_nll"]-paired["high_only_nll"]
    rows=[]
    for label,set_rows in (
        ("all_after_2024_04_20",paired),("only_2025",paired.loc[paired["day"].dt.year.eq(2025)]),
        ("recent_CD_0_4",paired.loc[paired["history_cd"].lt(5)]),("recent_CD_ge_5",paired.loc[paired["history_cd"].ge(5)])
    ):
        for policy,part in set_rows.groupby("policy"):
            d=part["delta"]
            lo,hi=paired_interval(part["day"],d)
            rows.append({"scope":label,"policy":policy,"events":len(part),"days":part["day"].nunique(),
                         "nll":part["xyz_nll"].mean(),"delta_vs_high":d.mean(),"lo":lo,"hi":hi,
                         "hit1":part["hit1"].sum(),"hit5":part["hit5"].sum()})
    summary=pd.DataFrame(rows)
    paired.to_csv(HERE/"external_policy_scores.csv",index=False)
    summary.to_csv(HERE/"external_policy_summary.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    run()
