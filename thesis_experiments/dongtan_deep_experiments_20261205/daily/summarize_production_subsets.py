"""Compare matched production variants by raw D−2 report state."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "chazhi_6306_new6" / "data" / "reference" / "production_daily.csv"
OUTPUT = HERE / "production"


def report_mask_rows(day):
    result = pd.DataFrame(index=day.index)
    result["advance"] = np.select([day["advance_valid"].ne(1), day["advance_m"].eq(0)], ["unknown", "zero"], "positive")
    result["state"] = np.select([day["opinion_valid"].ne(1), day["production_opinion"].eq("正常生产")],
                                ["unknown", "normal"], "not_normal")
    return result


def main():
    source = pd.read_csv(RAW, parse_dates=["source_day"]).set_index("source_day")
    assert source.index.is_unique
    metrics = pd.read_csv(OUTPUT / "event_scores.csv", parse_dates=["date"])
    metrics["asof_date"] = metrics["date"] - pd.Timedelta(days=2)
    source = report_mask_rows(source)
    metrics = metrics.merge(source, left_on="asof_date", right_index=True, how="left", validate="many_to_one")
    cols = ["split", "date", "event_id", "source_row", "band", "advance", "state"]
    assert metrics[["advance", "state"]].notna().all().all()
    pivot = metrics.pivot(index=cols, columns="model", values=["nll", "hit_1pct", "hit_5pct"])
    assert pivot.notna().all().all()
    frozen = "no_production"
    records = []
    for split, frame in pivot.groupby(level="split"):
        for split_var in ("advance", "state"):
            for state, selected in frame.groupby(level=split_var):
                for model in [name for name in metrics["model"].unique() if name != frozen]:
                    difference = selected["nll"][model] - selected["nll"][frozen]
                    block_mean = difference.groupby(difference.index.get_level_values("date").to_period("M")).agg(["sum", "size"])
                    sums, sizes = block_mean["sum"].to_numpy(), block_mean["size"].to_numpy()
                    low = high = np.nan
                    if len(sizes) >= 3:
                        rng = np.random.default_rng(20261205)
                        sel = rng.integers(len(sizes), size=(3000, len(sizes)))
                        low, high = np.quantile(sums[sel].sum(1) / sizes[sel].sum(1), (0.025, 0.975))
                    records.append({"split": split, "report_stratum": split_var, "state": state,
                                    "candidate": model, "baseline": frozen, "events": len(selected),
                                    "months": len(sizes), "candidate_nll": selected["nll"][model].mean(),
                                    "baseline_nll": selected["nll"][frozen].mean(), "delta_nll": difference.mean(),
                                    "q025": low, "q975": high,
                                    "delta_hit_1pct": int((selected["hit_1pct"][model] - selected["hit_1pct"][frozen]).sum()),
                                    "delta_hit_5pct": int((selected["hit_5pct"][model] - selected["hit_5pct"][frozen]).sum())})
    pd.DataFrame(records).to_csv(OUTPUT / "exploratory_d2_report_strata.csv", index=False)


if __name__ == "__main__":
    main()
