"""Score direct Chronos count quantiles and the probability of a nonzero count."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from run_forecasts import CUTOFFS, HERE, load, paired_ci


def interval_score(y, lower, upper):
    return upper - lower + 20 * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))


def loss(y, p):
    return np.where(y > 0, -np.log(p), -np.log1p(-p))


def run(folder):
    rates, _ = load()
    actual = rates["events"].to_numpy()
    recent = rates["recent_rate"].to_numpy()
    p0 = -np.expm1(-recent)
    lo0, hi0 = poisson.ppf([0.05, 0.95], recent[:, None]).T
    score0 = interval_score(actual, lo0, hi0)
    validation = rates["split"].eq("validation") & (rates.index <= CUTOFFS["select"])
    methods = {"recent_rate_poisson": (p0, lo0, hi0, 0.0)}
    for f in sorted(folder.glob("chronos-*.csv")):
        model = pd.read_csv(f, parse_dates=["day"], index_col="day")
        assert model.index.equals(rates.index)
        p = (99 * model["native_p_any_rounded"].to_numpy() + 0.5) / 100
        weights = (0, 0.25, 0.5, 0.75, 1)
        picked = min(weights, key=lambda w: (loss(actual[validation], ((1 - w) * p0 + w * p)[validation]).mean(), w))
        for label, w in (("native", 1), ("locked_occurrence_mix", picked)):
            methods[f"{f.stem}/{label}"] = ((1 - w) * p0 + w * p, model["q05"], model["q95"], w)

    output = []
    for name, (p, lo, hi, weight) in methods.items():
        occurrence = loss(actual, p)
        score = interval_score(actual, lo, hi)
        for split, group in rates.groupby("split"):
            mask = rates["split"].eq(split)
            delta = pd.Series((occurrence - loss(actual, p0))[mask], index=group.index)
            month_lo, month_hi, lo14, hi14 = paired_ci(delta)
            output.append({"model": name, "split": split, "days": len(group), "presence_weight": weight,
                           "presence_log_loss": occurrence[mask].mean(), "presence_delta_log_loss": delta.mean(),
                           "month_lo": month_lo, "month_hi": month_hi, "lo14": lo14, "hi14": hi14,
                           "presence_brier": ((p - (actual > 0)) ** 2)[mask].mean(),
                           "numeric_q05_q95_coverage": np.mean((lo <= actual)[mask] & (actual <= hi)[mask]),
                           "numeric_q05_q95_width": np.mean((hi - lo)[mask]),
                           "numeric_interval_score": np.mean(score[mask]),
                           "numeric_interval_score_delta": np.mean((score - score0)[mask])})
    pd.DataFrame(output).to_csv(folder / "native_distribution_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    run(parser.parse_args().results)
