from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "dongtan_validation_optimization_20261205/cross"))
from run_fixed_cohort_transfer import _paired_14day_interval  # noqa: E402

out = HERE / "results"
scores = pd.read_csv(out / "event_scores.csv", parse_dates=["day"])
early = scores.query("family == 'lagged_front' and prior_cd < 10")
models = ["pooled_bounded", "median", "median_bounded"]
rows = []
for (energy, portfolio), part in early.groupby(["threshold", "group"]):
    pairs = part.pivot(index=["event_id", "day"], columns="policy", values="nll").reset_index()
    for rule in models:
        difference = pairs[rule] - pairs["pooled_original"]
        interval = _paired_14day_interval(pairs, pairs["day"].min(), difference)
        rows.append({"threshold":energy, "group":portfolio, "policy":rule,
            "n":len(pairs), "delta_vs_original":difference.mean(),
            "block14_ci_lo":interval[0], "block14_ci_hi":interval[1]})
pd.DataFrame(rows).to_csv(out / "early_lagged_vs_original.csv", index=False)

