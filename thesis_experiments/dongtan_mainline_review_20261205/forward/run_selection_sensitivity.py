"""Repeat causal hard selection under alternative archive lags and loss weighting."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from run_forward_calibration import FIXED, POOL


def run(out, validation, archive):
    out.mkdir(parents=True, exist_ok=False)
    scores = pd.concat([pd.read_csv(item, parse_dates=["day"]) for item in (validation, archive)])
    wide = scores.pivot(index=["split","day","event_id"], columns="arm", values="xyz_nll").reset_index()
    sums = wide.groupby("day")[list(POOL)].sum()
    total = wide.groupby("day").size()
    average = sums.div(total, axis=0)
    target = wide.loc[~wide["split"].eq("validation")]
    result = []
    for delay, window, weight in product((2,7), (60,120,180), ("active_days","events")):
        for (split, day), frame in target.groupby(["split","day"]):
            cutoff = day - pd.Timedelta(days=delay)
            available = average.index[average.index <= cutoff]
            recent = available[available >= cutoff - pd.Timedelta(days=window-1)]
            if len(recent) < 12:
                recent = available[-min(12,len(available)):]
            assert recent[-1] <= cutoff
            risk = average.loc[recent].mean() if weight == "active_days" else sums.loc[recent].sum() / total.loc[recent].sum()
            choice = risk.sort_values(kind="stable").index[0]
            for _, row in frame.iterrows():
                result.append({"split":split,"day":day,"event_id":row["event_id"],"delay":delay,"window":window,
                               "selection_unit":weight,"choice":choice,"archive_last_day":recent[-1],"prior_days":len(recent),
                               "candidate_nll":row[choice],"baseline_nll":row["baseline"],"fixed_nll":row[FIXED]})
    records = pd.DataFrame(result)
    records["delta_fixed"] = records["candidate_nll"] - records["fixed_nll"]
    keys = ["split","delay","window","selection_unit"]
    table = records.groupby(keys, as_index=False).agg(events=("event_id","size"),nll=("candidate_nll","mean"),
                                                       fixed_nll=("fixed_nll","mean"),delta_fixed=("delta_fixed","mean"))
    records.to_csv(out / "event_scores.csv", index=False)
    table.to_csv(out / "summary.csv", index=False)
    print(table.groupby("split")[["nll","delta_fixed"]].agg(["min","max"]).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    run(args.out.resolve(), args.validation.resolve(), args.archive.resolve())
