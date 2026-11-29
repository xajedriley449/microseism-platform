"""Describe how often a target falls in a block with no historical activity."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    project = Path(__file__).resolve().parent
    manifest = project.parent / "chazhi_st_release_benchmark/cohorts/manifest.json"
    sites = json.loads(manifest.read_text(encoding="utf-8"))["sites"]
    event_score_file = project / "results/event_scores.csv"
    events = pd.read_csv(event_score_file, dtype={"site": str})
    records = []
    for site, group in events.groupby("site"):
        scores = group.pivot(index=["date", "event_id"], columns="method", values="density_nll")
        background_nll = -np.log(0.05 / sites[site]["volume_m3"])
        audit = pd.DataFrame({
            "regular_uniform_only": np.isclose(scores["regular"], background_nll, atol=1e-10, rtol=0),
            "octree_uniform_only": np.isclose(scores["octree"], background_nll, atol=1e-10, rtol=0),
            "delta": scores["octree"] - scores["regular"],
        })
        strata = audit.groupby(["regular_uniform_only", "octree_uniform_only"], as_index=False)
        summary = strata.agg(events=("delta", "size"), mean_delta=("delta", "mean"), total_delta=("delta", "sum"))
        records.append(summary.assign(site=site))
    pd.concat(records, ignore_index=True).to_csv(project / "results/support_audit.csv", index=False)


if __name__ == "__main__":
    main()
