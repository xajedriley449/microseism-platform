"""Recreate held-out 2022 daily region forecasts with unchanged spatial models."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "dongtan_mainline_review_20261205/alerts"))
from replay_daily_regions import CACHE, FLOOR, ablation, load, marginal_residual, mass_change, memory, risk_regions


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    context, _ = ablation.encoder.make_context()
    cohort = ablation.cases_with_extension(context)
    grid = context["geo"]
    axes = grid.z_edges, grid.y_edges, grid.x_edges
    dz, dy, dx = map(np.diff, axes)
    volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    flat_volume = volume.ravel()
    cap = min(volume.size, math.ceil(volume.sum() * 0.05 / flat_volume.min()) + 1)
    ids = {str(d): i for i, d in enumerate(context["xy"].days)}
    static = ablation.strict.static(context, device)
    models = ablation.encoder.load_ensemble("convgru", device)
    history, rates = load()
    archived = pd.read_csv(ROOT / "dongtan_mainline_review_20261205/alerts/results/all_day_predictions.csv", parse_dates=["day"])
    check_days = archived["day"].drop_duplicates().iloc[[0, 55, 101, 151, 205, 316, 382, 441, 475]]
    dates = rates.loc[rates["split"].eq("validation") | rates.index.isin(check_days)]
    assert len(dates.loc[dates["split"].eq("validation")]) == 365
    rows = []
    with torch.inference_mode():
        for i, (date, forecast) in enumerate(dates.iterrows(), 1):
            day = str(date.date())
            case = cohort.get((forecast["split"], day), [])
            assert len(case) == forecast["count"]
            occupied = np.ravel_multi_index(np.array([item[2] for item in case]).T, volume.shape) if case else np.empty(0, dtype=int)
            raw = ablation.encoder.predict_mass(models, context, ids[day], static, device).cpu().numpy()
            q = np.maximum(raw.astype(np.float64), FLOOR)
            q /= q.sum()
            h, n = memory(history, date, axes, volume, rates, (10_000, np.inf))
            mu = float(forecast["mu"])
            gate = mu / (mu + 0.35) if n else 0.0
            corrected = mass_change(q, sum(marginal_residual(q, h)) / 3, gate, "all_views")
            fields = {"baseline": q, "corrected": corrected}
            for owner, mass in fields.items():
                for budget, cells in risk_regions(mass, flat_volume, cap).items():
                    hits = int(np.isin(occupied, cells).sum())
                    for model, predicted in fields.items():
                        enclosed = predicted.ravel()[cells].sum()
                        risk = -np.expm1(-mu * enclosed)
                        rows.append({"split": forecast["split"], "day": date, "region": owner, "budget": budget,
                                     "model": model, "observed": bool(hits), "captured_events": hits,
                                     "conditional_mass": enclosed, "count_mean": mu, "probability": risk})
            if i % 50 == 0:
                print(f"{i} / {len(dates)}", flush=True)
    daily = pd.DataFrame(rows)
    keys = ["day", "region", "budget", "model"]
    a = daily.loc[daily["day"].isin(check_days)].set_index(keys).sort_index()
    b = archived.loc[archived["day"].isin(check_days)].set_index(keys).sort_index()
    assert a.index.equals(b.index)
    np.testing.assert_array_equal(a["captured_events"], b["captured_events"])
    for column in ("conditional_mass", "count_mean", "probability"):
        np.testing.assert_allclose(a[column], b[column], rtol=0, atol=1e-10)
    validation = daily.loc[daily["split"].eq("validation")]
    validation.to_csv(out / "all_day_2022.csv", index=False)
    audit = {"validation_days": int(validation["day"].nunique()), "validation_rows": len(validation),
             "validation_C+D_events": int(rates.loc[rates["split"].eq("validation"), "count"].sum()),
             "prior_check_days": len(check_days), "prior_check_rows": len(a),
             "max_probability_difference": float(np.max(np.abs(a["probability"] - b["probability"]))) }
    (out / "replay_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    with threadpool_limits(limits=1):
        run(options.out.resolve())
