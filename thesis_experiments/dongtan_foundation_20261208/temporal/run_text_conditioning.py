"""Evaluate a local native text-conditioned Chronos-3 with a matched numerical control."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from run_forecasts import CUTOFFS, FLOOR, HERE, LEVELS, MODES, MODEL_SHA, WINDOW
from run_forecasts import count_nll, load, paired_ci, regional_scores, score_models, sha256, summarize

from chronos import BaseChronosPipeline
from chronos.chronos3.text import Chronos3TextEncoder, ForecastTexts, ItemTranslation, Statement


EMBEDDING_SHA = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
NUMERIC = "chronos-3_matched_numeric"
TEXT = "chronos-3_numeric_plus_report_text"


def batch_inputs(days, context):
    items, texts, audit = [], {}, []
    for day in days:
        cutoff = day - pd.Timedelta(days=2)
        item_id = str(day.date())
        hist = context.loc[cutoff - pd.Timedelta(days=WINDOW - 1):cutoff, ["cd", *MODES["multienergy_operations"]]]
        assert len(hist) == WINDOW and hist.index[-1] == cutoff
        items.append(hist.assign(item_id=item_id).reset_index(names="timestamp"))
        last = hist.iloc[-1]
        if last["stopped_report"] == 1:
            sentence = "The last historical shift report recorded that mining production was stopped."
        elif last["advance_known"] == 1 and last["advance_m"] > 0:
            sentence = "The last historical shift report recorded active mining and positive face advance."
        elif last["advance_known"] == 1 and last["advance_m"] == 0:
            sentence = "The last historical shift report recorded zero face advance."
        else:
            sentence = None
        if sentence:
            texts[item_id] = ItemTranslation(cutoff=cutoff, statements=(
                Statement(sentence=sentence, type="waypoint", episodes=((-1, -1),)),))
        audit.append({"day": day, "cutoff": cutoff, "report_excerpt_summary": sentence, "text_scored": bool(sentence)})
    return pd.concat(items, ignore_index=True), ForecastTexts(freq="D", prediction_length=2, text_version=1, items=texts), audit


def predict(out, device):
    rates, history = load()
    weights = HERE / "weights" / "chronos-3"
    embeddings = HERE / "weights" / "qwen3-embedding-0.6b"
    assert (weights / "revision.txt").read_text().strip() == MODEL_SHA["chronos-3"]
    assert (embeddings / "revision.txt").read_text().strip() == EMBEDDING_SHA
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pipe = BaseChronosPipeline.from_pretrained(weights, device_map=device, local_files_only=True)
    pipe.text_encoder = Chronos3TextEncoder(pipe.model.text_config, device=device, model_id=str(embeddings))
    controls = {NUMERIC: [], TEXT: []}
    audit_rows = []
    kwargs = {"prediction_length": 2, "target": "cd", "quantile_levels": LEVELS.tolist(), "freq": "D",
              "batch_size": 24, "context_length": WINDOW, "cross_learning": False,
              "context_upsampling": False, "symmetric_averaging": False, "trend_differencing": False}
    start = perf_counter()
    with torch.inference_mode():
        for i in range(0, len(rates), 42):
            days = rates.index[i:i + 42]
            frame, texts, audit = batch_inputs(days, history)
            audit_rows.extend(audit)
            matrices = []
            for method, content in ((NUMERIC, None), (TEXT, texts)):
                predictions = pipe.predict_df(frame, text=content, **kwargs)
                wanted = predictions.loc[predictions["timestamp"].eq(pd.to_datetime(predictions["item_id"]))]
                assert pd.DatetimeIndex(wanted["timestamp"]).equals(days)
                matrix = wanted[[str(q) for q in LEVELS]].to_numpy(dtype=float)
                assert np.isfinite(matrix).all()
                matrix = np.sort(np.maximum(matrix, 0), axis=1)
                result = np.trapezoid(np.concatenate((matrix[:, :1], matrix, matrix[:, -1:]), axis=1),
                                      np.r_[0, LEVELS, 1], axis=1)
                controls[method].extend(np.maximum(result, FLOOR))
                matrices.append(result)
            unconditioned = np.array([not row["text_scored"] for row in audit])
            if unconditioned.any():
                np.testing.assert_allclose(matrices[0][unconditioned], matrices[1][unconditioned], atol=5e-4, rtol=1e-4)
            if i == 0 or i + 42 >= len(rates):
                print(f"Native text-conditioned predictions: {min(i+42, len(rates))}/{len(rates)} dates", flush=True)
    elapsed = perf_counter() - start
    result, selection = score_models(rates, {"recent_rate": rates["recent_rate"].to_numpy(),
                                             **{m: np.asarray(y) for m, y in controls.items()}})
    summaries = summarize(result)
    paired = []
    for split, days in rates.groupby("split"):
        for arm in ("zero_shot_rate", "locked_mix"):
            text = result.loc[result["model"].eq(TEXT) & result["arm"].eq(arm), "count_nll"].loc[days.index]
            numeric = result.loc[result["model"].eq(NUMERIC) & result["arm"].eq(arm), "count_nll"].loc[days.index]
            dif = text - numeric
            lom, him, lo14, hi14 = paired_ci(dif)
            paired.append({"split": split, "arm": arm, "delta_text_vs_numeric": float(dif.mean()),
                           "lo_month": lom, "hi_month": him, "lo14": lo14, "hi14": hi14})
    audit = pd.DataFrame(audit_rows)
    assert audit["cutoff"].eq(audit["day"] - pd.Timedelta(days=2)).all()
    audit.assign(numeric_rate=controls[NUMERIC], text_rate=controls[TEXT]).to_csv(out / "dated_text_audit.csv", index=False)
    summaries.to_csv(out / "count_summary.csv", index=False)
    selection.to_csv(out / "validation_weights.csv", index=False)
    regional_scores(result).to_csv(out / "regional_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "matched_text_delta.csv", index=False)
    receipt = {"chronos_revision": MODEL_SHA["chronos-3"], "embedding_revision": EMBEDDING_SHA,
               "text_days": int(audit["text_scored"].sum()), "score_days": len(audit),
               "forecast_seconds": elapsed, "batch_options": kwargs,
               "selection_last_day": str(CUTOFFS["select"].date()), "script_sha256": sha256(Path(__file__)),
               "protocol_sha256": sha256(HERE / "text_protocol.md"),
               "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None}
    (out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(summaries.query("split != 'validation'").round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    predict(args.out, args.device)
