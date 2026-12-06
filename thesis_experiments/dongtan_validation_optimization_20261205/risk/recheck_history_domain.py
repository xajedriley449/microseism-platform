"""Re-run the archived sparse-history switching audit on the exact frozen XYZ domain."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

from calibrate_region_risk import ROOT, exact_target_domain, load


HERE = Path(__file__).resolve().parent
FORWARD = ROOT / "dongtan_mainline_review_20261205/forward"
sys.path.insert(0,str(FORWARD))
import run_history_support as reference


def main():
    events, rates = load()
    scoped, _ = exact_target_domain(events,rates)
    out = HERE / "exact_history_domain"
    with patch.object(reference,"load",lambda: (scoped,rates)):
        reference.run(out, FORWARD / "results/reconstructed_2022_scores.csv",
                      ROOT / "dongtan_deep_experiments_20261205/cross_view/results/event_scores.csv")
    options = pd.read_csv(out / "paired_event_support.csv",parse_dates=["day"])
    broader = pd.read_csv(FORWARD / "history_support/paired_event_support.csv",parse_dates=["day"])
    comparison = options[["event_id","split","day","n_high_60d","history_band"]].merge(
        broader[["event_id","n_high_60d","history_band"]],on="event_id",how="inner",validate="one_to_one",suffixes=("_exact","_broader"))
    assert len(comparison)==185
    assert (comparison["n_high_60d_exact"] <= comparison["n_high_60d_broader"]).all()
    comparison.to_csv(out / "history_changes.csv",index=False)
    print(comparison.groupby(["split","history_band_exact"],as_index=False).size().to_string(index=False))
    print((out / "threshold_frozen.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
