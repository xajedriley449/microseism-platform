"""Check that another forecast item's context can never alter a scored item."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_forecasts import HERE, LEVELS, MODEL_SHA, MODES, WINDOW, load
from chronos import BaseChronosPipeline


def context_for(history, day):
    stop = pd.Timestamp(day) - pd.Timedelta(days=2)
    frame = history.loc[stop - pd.Timedelta(days=WINDOW - 1):stop]
    assert frame.index[-1] == stop and len(frame) == WINDOW
    return {"target": frame["cd"].to_numpy(dtype=np.float32),
            "past_covariates": {c: frame[c].to_numpy(dtype=np.float32) for c in MODES["multienergy_operations"]}}


def verify(folder, device):
    _, history = load()
    options = {"prediction_length": 2, "quantile_levels": LEVELS.tolist(), "batch_size": 24,
               "context_length": WINDOW, "cross_learning": False}
    audit = []
    for model in MODEL_SHA:
        path = HERE / "weights" / model
        pipe = BaseChronosPipeline.from_pretrained(path, device_map=device, local_files_only=True)
        archive = pd.read_csv(folder / f"{model}_multienergy_operations.csv", parse_dates=["day"]).set_index("day")
        for early, late in [("2022-07-10", "2023-07-10"), ("2023-06-25", "2024-03-25"),
                            ("2024-01-19", "2024-04-10")]:
            anchored = context_for(history, early)
            companion = context_for(history, late)
            synthetic = {"target": np.full_like(companion["target"], 999.0),
                         "past_covariates": {c: np.full_like(a, 888.0) for c, a in companion["past_covariates"].items()}}
            with torch.inference_mode():
                isolated, _ = pipe.predict_quantiles([anchored], **options)
                same_batch, _ = pipe.predict_quantiles([anchored, companion], **options)
                poisoned, _ = pipe.predict_quantiles([anchored, synthetic], **options)
            values = [a[0][0, 1].float().cpu().numpy() for a in (isolated, same_batch, poisoned)]
            np.testing.assert_allclose(values[1], values[0], atol=2e-4, rtol=1e-4)
            np.testing.assert_allclose(values[2], values[0], atol=2e-4, rtol=1e-4)
            np.testing.assert_allclose(np.sort(np.maximum(values[0], 0))[[4, 49, 94]],
                                       archive.loc[early, ["q05", "q50", "q95"]].to_numpy(dtype=float),
                                       atol=2e-4, rtol=1e-4)
            audit.append({"model": model, "forecast_day": early, "companion_day": late,
                          "max_abs_change_under_poisoning": float(np.max(np.abs(values[0] - values[2])))})
        del pipe
        if device == "cuda":
            torch.cuda.empty_cache()
    (folder / "cross_date_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(audit)} forecast dates with poisoned later companions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    verify(args.out, args.device)
