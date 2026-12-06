"""Re-score archived temporal forecasts under the observational overlap checks."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, xlogy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "chazhi_6306_new6" / "results" / "dongtan_end_to_end_replay_v1" / "6306_main"
OVERLAP = HERE / "monitoring" / "calendar_comparison.csv"
FORECASTS = ARCHIVE / "temporal_forecasts.csv"
SUMMARY = ARCHIVE / "temporal_evaluation_table.csv"
FIRST, LAST = "2023-01-01", "2024-01-18"


def scores(frame, y_any, count):
    p = frame["p_any"].clip(1e-15, 1 - 1e-15).to_numpy()
    mu = frame["mu"].to_numpy()
    nll = float(np.mean(mu - xlogy(count, mu.clip(1e-15)) + gammaln(count + 1))) if count is not None else np.nan
    return {"days": len(frame), "positive_days": int(y_any.sum()), "brier": float(np.mean((p - y_any) ** 2)),
            "occurrence_log_loss": float(-np.mean(np.where(y_any, np.log(p), np.log1p(-p)))), "poisson_nll": nll}


def run():
    forecasts = pd.read_csv(FORECASTS, parse_dates=["day", "asof_day"]).query("split == 'evaluation' and threshold_j == 10000")
    assert not forecasts.duplicated(["day", "model"]).any()
    assert (forecasts["asof_day"] == forecasts["day"] - pd.Timedelta(days=2)).all()
    days = pd.read_csv(OVERLAP, parse_dates=["date"]).set_index("date").loc[FIRST:LAST]
    assert len(days) == 383 and days["report_cd"].notna().all()
    days["report_cd"] = days["report_cd"].astype(bool)
    mismatch = days["catalog_cd"].ne(days["report_cd"])
    assert mismatch.sum() == 1
    rows = []
    for name, frame in forecasts.groupby("model"):
        pair = frame.set_index("day").sort_index().join(days, validate="one_to_one")
        assert len(pair) == 383 and pair["n_obs"].eq(pair["n_cd"]).all()
        archived = pair["n_obs"].to_numpy()
        same = pair["catalog_cd"].eq(pair["report_cd"]).to_numpy()
        all_report = pair["report_cd"].to_numpy()
        # The daily report establishes an exceedance, with exact exceedance count unknown.
        lower_count = np.maximum(archived, all_report.astype(int))
        clean = pair.loc[same]
        for cohort, sample, observed, count in (
            ("catalog_all", pair, archived > 0, archived),
            ("agreement_only", clean, archived[same] > 0, archived[same]),
            ("report_labels_occurrence_only", pair, all_report, None),
            ("illustrative_one_added_count", pair, all_report, lower_count),
        ):
            rows.append({"cohort": cohort, "model": name, **scores(sample, observed, count)})
    computed = pd.DataFrame(rows)
    source = pd.read_csv(SUMMARY).query("threshold_j == 10000").set_index("model")
    recon = computed.query("cohort == 'catalog_all'").set_index("model")
    for new, old in (("brier", "brier"), ("poisson_nll", "nll")):
        np.testing.assert_allclose(recon[new], source[old].reindex(recon.index), rtol=0.0, atol=1e-12)
    computed.to_csv(HERE / "monitoring" / "temporal_coverage_sensitivity.csv", index=False)
    checks = {"audit_inputs_sha256": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                                      for path in (OVERLAP, FORECASTS, SUMMARY, Path(__file__))},
              "matched_d2_model_dates": True, "archive_baseline_reproduced": True,
              "main_report_only_date": days.index[mismatch][0].date().isoformat(),
              "report_only_energy_j": float(days.loc[mismatch, "report_max_energy_j"].iloc[0]),
              "notes": "Same archived forecasts, no fitting and no new features. The one-added-count calculation is counterfactual and leaves other catalogue counts unchanged. The daily report gives the max energy, not the count above the comparison threshold."}
    (HERE / "monitoring" / "sensitivity_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(computed.loc[computed["model"].isin(("recent_rate", "constant_rate", "combined_above_only"))].to_string(index=False))
    print(checks["main_report_only_date"], checks["report_only_energy_j"])


if __name__ == "__main__":
    run()
