"""Matched Qwen prompt ablation adding only D−2 production evidence."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_forecast import block_ci, compare_regions, fit_controls
from run_qwen_trials import (ALPHAS, CHECKED, FORECAST_FORMAT, FORECAST_INSTRUCTIONS, Qwen, STATUSES,
                             digest, forecast_scores, load_forecast_cohort, numeric_payload,
                             validation_before_holdout, write_json)


INSTRUCTIONS = FORECAST_INSTRUCTIONS + (
    "另提供截至截止日的生产记录。operation表示截止日D−2已报告状态，advance_m为该日进尺，"
    "weekly_advance为截至该日最近7日有效报告的总进尺，known_days为其中有效记录数量。"
    "资料缺失用null，已报告的零是有效事实。截止日的状态只辅助判断第二预测步。"
)


def operating_inputs(asof_days):
    reports = pd.read_csv(CHECKED, parse_dates=["source_day"]).set_index("source_day", verify_integrity=True)
    index = pd.date_range(min(asof_days) - pd.Timedelta(days=6), max(asof_days))
    records = reports.reindex(index)
    advance = records["advance_m"].where(records["advance_valid"].eq(1))
    production = records["production_opinion"].map(STATUSES).where(records["opinion_valid"].eq(1))
    weekly = advance.rolling(7, min_periods=1)
    result = pd.DataFrame({"advance_m": advance, "operation": production,
                           "weekly_advance": weekly.sum(), "known_days": weekly.count()}, index=index)
    return result.loc[pd.Index(asof_days)]


def native(value):
    if pd.isna(value):
        return None
    if isinstance(value, str):
        return value
    return round(float(value), 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    counts, cohort, prior = load_forecast_cohort()
    base = pd.read_csv(out / "forecast_daily.csv", parse_dates=["day", "asof_day"])
    pd.testing.assert_frame_equal(base[cohort.columns], cohort.reset_index(drop=True), check_dtype=False)
    operating = operating_inputs(cohort["asof_day"])
    model = Qwen(out / "raw_operations.jsonl")
    write_json(out / "operations_protocol.json", {
        **model.receipt, "prompt": INSTRUCTIONS, "d2_reports_sha256": digest(CHECKED),
        "locked_comparison_sha256": digest(out / "forecast_daily.csv"), "alpha_candidates": ALPHAS,
        "validation": "2022 only, mean Poisson NLL", "generator_sha256": digest(Path(__file__)),
    })
    rows = []
    try:
        for i, row in enumerate(cohort.itertuples(), start=1):
            fields = {key: native(value) for key, value in operating.loc[row.asof_day].items()}
            payload = {**numeric_payload(counts, row.asof_day, prior), **fields}
            raw = model.complete(INSTRUCTIONS, json.dumps(payload, separators=(",", ":")), FORECAST_FORMAT, 32)
            value = raw.get("mean_count") if isinstance(raw, dict) else None
            ok = type(value) in (int, float) and math.isfinite(value) and value >= 0
            rows.append({"day": row.day, "asof_day": row.asof_day, "split": row.split, "observed": row.observed,
                         "recent_rate": row.recent_rate, "qwen_rate": value if ok else row.recent_rate,
                         "qwen_fallback": not ok, **fields})
            if i % 100 == 0:
                print(f"Operations cases {i}/{len(cohort)}", flush=True)
    finally:
        model.unload()

    daily = pd.DataFrame(rows)
    validation = validation_before_holdout(daily)
    weights = {alpha: forecast_scores(validation["observed"],
                                     (1 - alpha) * validation["recent_rate"] + alpha * validation["qwen_rate"])
               .poisson_nll.mean() for alpha in ALPHAS}
    selected = min(weights, key=lambda alpha: (weights[alpha], alpha))
    daily["frozen_blend"] = (1 - selected) * daily["recent_rate"] + selected * daily["qwen_rate"]
    daily["qwen_history_only"] = base["qwen_rate"]
    daily["frozen_history_only_blend"] = base["frozen_blend"]
    assert daily["day"].equals(base["day"])
    daily.to_csv(out / "operations_daily.csv", index=False, encoding="utf-8-sig")
    summaries = []
    for split, part in daily.groupby("split", sort=False):
        for method in ("recent_rate", "qwen_history_only", "frozen_history_only_blend", "qwen_rate", "frozen_blend"):
            score = forecast_scores(part["observed"], part[method])
            for metric in ("poisson_nll", "brier", "logloss"):
                values = np.asarray(getattr(score, metric))
                result = {"split": split, "method": method, "metric": metric, "score": values.mean(), "days": len(part)}
                for control in ("recent_rate", "frozen_history_only_blend"):
                    expected = forecast_scores(part["observed"], part[control])
                    delta = values - np.asarray(getattr(expected, metric))
                    lower, upper = block_ci(delta)
                    prefix = "recent" if control == "recent_rate" else "history_blend"
                    result.update({f"delta_vs_{prefix}": delta.mean(), f"{prefix}_lo14": lower, f"{prefix}_hi14": upper})
                summaries.append(result)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "operations_comparison.csv", index=False, encoding="utf-8-sig")
    fit_controls(counts, daily)
    compare_regions(daily).to_csv(out / "operations_fixed_regions.csv", index=False, encoding="utf-8-sig")
    write_json(out / "operations_selection.json", {"alpha": selected, "validation_nll": weights,
               "selection_days": len(validation), "selection_last_day": str(validation.day.max().date()),
               "valid_forecasts": int((~daily["qwen_fallback"]).sum()), "asof_cutoff_days": 2})
    print(f"Operations complete: {len(cohort)} days, selected weight {selected}", flush=True)


if __name__ == "__main__":
    main()
