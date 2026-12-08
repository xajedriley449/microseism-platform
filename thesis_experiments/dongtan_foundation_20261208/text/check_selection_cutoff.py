"""Recheck cached Qwen predictions using the cutoff of the first held-out issue."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_forecast import compare_counts, compare_regions, fit_controls
from run_qwen_trials import ALPHAS, forecast_scores, load_forecast_cohort, validation_before_holdout, write_json


def run(out):
    counts, cohort, _ = load_forecast_cohort()
    selected = {}
    for kind, filename in (("history", "forecast_daily.csv"), ("operations", "operations_daily.csv")):
        data = pd.read_csv(out / filename, parse_dates=["day", "asof_day"])
        pd.testing.assert_frame_equal(data[cohort.columns], cohort.reset_index(drop=True), check_dtype=False)
        validation = validation_before_holdout(data)
        loss = {w: forecast_scores(validation["observed"],
                                   (1 - w) * validation["recent_rate"] + w * validation["qwen_rate"]).poisson_nll.mean()
                for w in ALPHAS}
        chosen = min(loss, key=lambda x: (loss[x], x))
        np.testing.assert_allclose(data["frozen_blend"], (1 - chosen) * data["recent_rate"] + chosen * data["qwen_rate"],
                                   atol=1e-12, rtol=0)
        selected[kind] = {"alpha": chosen, "days": len(validation), "last_day": str(validation.day.max().date()), "nll": loss}
        controls = fit_controls(counts, data)
        if kind == "operations":
            compare_regions(data).to_csv(out / "operations_fixed_regions_strict.csv", index=False, encoding="utf-8-sig")
        else:
            compare_counts(data).to_csv(out / "count_control_comparison_strict.csv", index=False, encoding="utf-8-sig")
            compare_regions(data).to_csv(out / "fixed_region_comparison_strict.csv", index=False, encoding="utf-8-sig")
        selected[kind]["simple_controls"] = controls
    write_json(out / "strict_calendar_recheck.json", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    run(parser.parse_args().out)
