"""Check Chronos-3 context length and the sparse D-grade branch under the same chronology."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_forecasts as design


def d_archive(rates, history):
    early = pd.read_csv(design.MAIN, parse_dates=["day", "asof_day"])
    early = early.query("threshold_j == 100000 and model == 'recent_rate'").rename(columns={"n_obs": "events"})
    late = pd.read_csv(design.EXT / "daily_forecasts.csv", parse_dates=["day", "asof_day"])
    late = late.query("threshold_j == 100000 and model == 'd_fixed_mark'").rename(
        columns={"observed": "events"}).assign(split="extension")
    marked = pd.concat([early, late]).set_index("day").sort_index()
    fields = marked[["split", "asof_day", "events", "mu"]].rename(columns={"mu": "recent_rate"})
    assert fields.index.equals(rates.index) and fields["asof_day"].equals(rates["asof_day"])
    np.testing.assert_array_equal(history.loc[fields.index, "D"], fields["events"])
    return fields


def run(out, device):
    out.mkdir(parents=True, exist_ok=False)
    rates, history = design.load()
    controls = {"recent_rate": rates["recent_rate"].to_numpy()}
    original_window = design.WINDOW
    existing = pd.read_csv(design.HERE / "已核验结果/chronos-3_multienergy_operations.csv", index_col="day", parse_dates=["day"])
    assert existing.index.equals(rates.index)
    controls["chronos-3_window_120"] = existing["raw_rate"].to_numpy()
    evidence = {"chronos_revision": design.MODEL_SHA["chronos-3"], "windows": (60, 120, 365), "context_cases": {}}
    for length in (60, 365):
        design.WINDOW = length
        predicted, fit = design.predict("chronos-3", rates.index, history, "multienergy_operations", device, 24)
        assert predicted["history_end"].eq(rates["asof_day"]).all()
        predicted.to_csv(out / f"context_{length}_days.csv")
        controls[f"chronos-3_window_{length}"] = predicted["raw_rate"].to_numpy()
        evidence["context_cases"][length] = fit
    design.WINDOW = original_window
    scores, selection = design.score_models(rates, controls)
    design.summarize(scores).to_csv(out / "context_count_summary.csv", index=False)
    selection.to_csv(out / "context_validation_weights.csv", index=False)
    design.regional_scores(scores).to_csv(out / "context_regional_summary.csv", index=False)

    d = d_archive(rates, history)
    d_context = history.assign(cd=history["D"], D=history["cd"] - history["D"])
    d_controls = {"recent_rate": d["recent_rate"].to_numpy()}
    for mode in ("history", "multienergy_operations"):
        pred, receipt = design.predict("chronos-3", d.index, d_context, mode, device, 24)
        assert pred["history_end"].eq(d["asof_day"]).all()
        d_controls[f"chronos-3_d_{mode}"] = pred["raw_rate"].to_numpy()
        pred.to_csv(out / f"direct_d_{mode}.csv")
        evidence[f"d_{mode}"] = receipt
    checked = history.loc[:design.CUTOFFS["fit"]]
    mark = float((checked["D"].sum() + 1) / (checked["cd"].sum() + 2))
    d_controls["recent_cd_frozen_mark"] = np.maximum(design.FLOOR, mark * rates["recent_rate"].to_numpy())
    d_controls["chronos3_cd_frozen_mark"] = np.maximum(design.FLOOR, mark * controls["chronos-3_window_120"])
    d_scores, d_selection = design.score_models(d, d_controls)
    design.summarize(d_scores).to_csv(out / "d_count_summary.csv", index=False)
    d_selection.to_csv(out / "d_validation_weights.csv", index=False)
    evidence["frozen_d_mark"] = mark
    evidence["d_mark_fit_last_day"] = str(checked.index.max().date())
    evidence["d_cohorts"] = d.groupby("split")["events"].agg(["size", "sum"]).to_dict("index")
    evidence["d_archive_baseline"] = {"evaluation": "d recent_rate", "extension": "d_fixed_mark"}
    evidence["d_feature_redirect"] = {"cd": "D target", "D": "C-only history"}
    evidence["context_change_role"] = "retrospective sensitivity; primary result remains the declared 120-day setup"
    (out / "verification.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run(args.out, args.device)
