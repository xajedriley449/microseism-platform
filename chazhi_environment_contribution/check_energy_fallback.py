"""Compare a one-parameter historical anchor with the archived energy derivation."""

import json

import numpy as np
import pandas as pd

from energy_marks import ENERGY_BANDS
from run_energy_fields import OUTPUT
from spatial_attribution import intervals

LEVELS = (0., .25, .5, .75, 1.)


def loss(actual, predicted):
    error = predicted - actual
    return float(np.abs(error).mean()), float(np.sqrt(np.mean(error**2)))


def check_site(site):
    folder = OUTPUT / site
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(folder / "daily_energy.csv")
    rows = daily[daily.model.eq(protocol["selected_model"])].sort_values("day")
    valid = rows.phase.eq("validation").to_numpy()
    test = rows.phase.eq("evaluation").to_numpy()
    assert valid.any() and test.any() and rows.day[valid].max() < rows.day[test].min()
    actual = rows.actual_j.to_numpy() / 1000
    raw = rows.recent9_j.to_numpy() / 1000
    minimum = rows.expected_count.to_numpy() * protocol["threshold_j"] / 1000
    source = rows[f"expected_j_{protocol['energy_mode']}"].to_numpy() / 1000
    if np.any(source < minimum - 1e-6):
        raise ValueError("Existing energy prediction violates the count-implied minimum")
    anchor = np.maximum(raw, minimum)
    spread = np.column_stack([(1 - w) * anchor + w * source for w in LEVELS])
    np.testing.assert_allclose(spread[:, -1], source, rtol=1e-10)
    if np.any(spread < minimum[:, None] - 1e-6):
        raise ValueError("Combined prediction violates the count-implied minimum")
    candidates = [loss(actual[valid], a[valid]) for a in spread.T]
    best_mae = min(range(len(LEVELS)), key=lambda i: candidates[i][0])
    best_rmse = min(range(len(LEVELS)), key=lambda i: candidates[i][1])
    raw_loss = np.abs(raw[test] - actual[test])
    anchor_loss = np.abs(anchor[test] - actual[test])
    result = []
    for i, (model, weight, estimate) in enumerate([("raw_recent9", np.nan, raw),
                                       *(("compatible_blend", w, col) for w, col in zip(LEVELS, spread.T, strict=True))]):
        vm, vr = loss(actual[valid], estimate[valid])
        tm, tr = loss(actual[test], estimate[test])
        test_loss = np.abs(estimate[test] - actual[test])
        improvements = np.column_stack([raw_loss - test_loss, anchor_loss - test_loss])
        low, high = intervals(improvements, rows.day[test].to_numpy())
        result.append({"site": site, "threshold_j": protocol["threshold_j"], "method": model, "derived_weight": weight,
                       "validation_rmse_selected": i == best_rmse + 1, "validation_mae_selected": i == best_mae + 1,
                       "validation_mae_kj": vm, "validation_rmse_kj": vr, "evaluation_mae_kj": tm,
                       "evaluation_rmse_kj": tr, "mae_gain_vs_raw_kj": improvements[:, 0].mean(),
                       "mae_gain_vs_raw_lo": low[0], "mae_gain_vs_raw_hi": high[0],
                       "mae_gain_vs_compatible_lo": low[1], "mae_gain_vs_compatible_hi": high[1],
                       "evaluation_days": int(test.sum()), "raw_below_count_minimum_days": int((raw[test] < minimum[test]).sum())})
    return pd.DataFrame(result)


def main():
    table = pd.concat([check_site(site) for site in ENERGY_BANDS], ignore_index=True)
    table.to_csv(OUTPUT / "历史锚定能量对照.csv", index=False, encoding="utf-8-sig")
    print(table[table.method.eq("raw_recent9") | table.validation_rmse_selected | table.validation_mae_selected]
          [["site", "method", "derived_weight", "validation_rmse_selected", "validation_mae_selected",
            "evaluation_mae_kj", "evaluation_rmse_kj", "mae_gain_vs_raw_lo", "mae_gain_vs_raw_hi"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
