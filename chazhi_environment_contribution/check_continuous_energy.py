"""Repeat the conditional energy comparison without binning the target."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

from energy_marks import ENERGY_BANDS, MarkFeatures, bands
from fields import Fields
from run_energy_fields import OUTPUT, mark_samples, phase_events
from site_data import load_site
from spatial_attribution import intervals

REGULARIZATION = (0.001, 0.01, 0.05)
HISTORY = ("train_median", "recent_median", "daily_ridge")
LOCAL = ("local_ridge", "environment_ridge")


def predict_median(x, y, val_x, val_y, test_x):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .05)
    train = np.clip((x - center) / scale, -6., 6.)
    val = np.clip((val_x - center) / scale, -6., 6.)
    test = np.clip((test_x - center) / scale, -6., 6.)
    candidates = []
    for penalty in REGULARIZATION:
        fit = QuantileRegressor(quantile=.5, alpha=penalty, solver="highs").fit(train, y)
        val_prediction = np.maximum(fit.predict(val), 0.)
        error = np.mean(np.abs(val_prediction - val_y))
        candidates.append((round(error, 10), -penalty, np.maximum(fit.predict(test), 0.)))
    return min(candidates, key=lambda x: x[:2])


def recent_medians(field, events, training_log, threshold):
    days = np.sort(events.day.unique())
    median = np.median(training_log)
    # Shrink short issue-time windows with seven fixed training median pseudo-events.
    fixed = np.repeat(median, 7)
    result = {}
    for day in days:
        entries, _, _ = field.rows(day)
        energy = field.energy[entries][field.is_high[entries]]
        result[day] = np.median(np.r_[fixed, np.log10(energy / threshold)])
    return events.day.map(result).to_numpy()


def compare(site):
    edges = np.asarray(ENERGY_BANDS[site])
    threshold = edges[0]
    field = Fields(load_site(site, threshold, zhaolou_local=True))
    phases = {phase: rows for phase, rows in field.site.days.groupby("split")}
    train_events = phase_events(field, phases["train"])
    marks = np.bincount(bands(train_events.energy_j, edges), minlength=3) + .5
    mark = MarkFeatures(field, edges, marks / marks.sum())
    train, train_j = mark_samples(field, mark, phases["train"])
    valid, val_j = mark_samples(field, mark, phases["validation"])
    test, test_j = mark_samples(field, mark, phases["evaluation"])
    events = phase_events(field, phases["evaluation"])
    val_events = phase_events(field, phases["validation"])
    truth, val_truth, test_truth = (np.log10(energy / threshold) for energy in (train_j, val_j, test_j))
    m = np.median(truth)
    m_val = recent_medians(field, val_events, truth, threshold)
    m_test = recent_medians(field, events, truth, threshold)
    fitted = {"train_median": (np.abs(val_truth - m).mean(), np.nan, np.full(len(test_j), m)),
              "recent_median": (np.abs(val_truth - m_val).mean(), np.nan, m_test)}
    for name in ("daily_ridge", *LOCAL):
        fitted[name] = predict_median(train[name], truth, valid[name], val_truth, test[name])
    history = min(HISTORY, key=lambda name: fitted[name][0])
    local = min(LOCAL, key=lambda name: fitted[name][0])
    base_loss = np.abs(test_truth - fitted[history][2])
    rows = []
    for name, (val_loss, penalty, prediction) in fitted.items():
        loss = np.abs(test_truth - prediction)
        gain = base_loss - loss
        lo, hi = intervals(gain[:, None], events.day.to_numpy())
        rows.append({"site": site, "threshold_j": threshold, "events": len(events), "model": name,
                     "selected_history": name == history, "selected_local": name == local,
                     "penalty": -penalty, "validation_log10_mae": val_loss,
                     "evaluation_log10_mae": loss.mean(), "log10_mae_gain_vs_history": gain.mean(),
                     "ci_low": lo[0], "ci_high": hi[0],
                     "evaluation_median_abs_error_kj": np.median(np.abs(threshold * 10**prediction - test_j)) / 1000})
    pd.DataFrame(rows).to_csv(OUTPUT / site / "continuous_energy.csv", index=False, encoding="utf-8-sig")
    print(site, "continuous", history, local, "done", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=ENERGY_BANDS)
    for site in parser.parse_args().only or ENERGY_BANDS:
        compare(site)


if __name__ == "__main__":
    main()
