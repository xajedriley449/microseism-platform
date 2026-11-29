"""Exploratory 72-hour threshold exceedance with archived geometry summaries."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from count_attribution import _blocks, _mean_and_interval
from fields import Fields
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site
from trial_z_qt_count import Fold, folds


OUTPUT = HERE / "results_geometry_review" / "onset"
HORIZON = 3
BLOCK_LENGTHS = (14, 21)
BASELINE = ("hist_total", "hist_cd", "hist_recent_cd", "route3_weighted", "pairs_at_60m")
ARM_EXTRAS = {
    "baseline": (), "track": ("trajectory_support",), "surface": ("surface_support",),
    "both": ("trajectory_support", "surface_support"),
}
REGULARIZATION = (.03, .3, 3.)


def future_target(table):
    """Require all covered days in [D,D+3) to belong to the issue day's phase."""
    look_up = {d: (phase, count) for d, phase, count in zip(table.day, table.split, table.n_cd, strict=True)}
    counts = []
    for d, phase in zip(table.day, table.split, strict=True):
        window = [look_up.get(d + i) for i in range(HORIZON)]
        counts.append(sum(item[1] for item in window) if all(item is not None and item[0] == phase for item in window)
                      else np.nan)
    return np.asarray(counts, dtype=float)


def exposure_features(field, day):
    recent, _, _ = field.rows(int(day))
    points = field.points[recent]
    n = len(points)
    fraction = 0.
    if n > 1:
        tree = cKDTree(points)
        fraction = (tree.count_neighbors(tree, 60.) - n) / (n * (n-1))
    row = field.count_features(day)
    row["pairs_at_60m"] = fraction
    return row


def purge_fold(fold, day, covered):
    train = fold.train & covered & (day + HORIZON - 1 < day[fold.validation].min())
    validation = fold.validation & covered & (day + HORIZON - 1 < day[fold.evaluation].min())
    return Fold(fold.name, train, validation, fold.evaluation & covered)


def log_losses(target, probability):
    safe = np.clip(probability, 1.e-10, 1. - 1.e-10)
    return -(target * np.log(safe) + (1-target) * np.log1p(-safe))


def fit_arm(table, target, fold, columns):
    matrix = table[list(columns)].to_numpy(dtype=float)
    scaler = StandardScaler().fit(matrix[fold.train])
    matrix = scaler.transform(matrix)
    candidates = []
    for c in REGULARIZATION:
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=500).fit(matrix[fold.train], target[fold.train])
        p = model.predict_proba(matrix)[:, 1]
        validation = log_losses(target[fold.validation], p[fold.validation]).mean()
        candidates.append((float(validation), c, p))
    return min(candidates, key=lambda result: (round(result[0], 12), result[1]))


def score(predictions):
    rows = []
    for site, site_data in predictions.groupby("site", sort=False):
        stages = dict(tuple(site_data.groupby("fold", sort=False)))
        stages["rolling_all"] = site_data[site_data.fold.ne("frozen")]
        for stage, data in stages.items():
            if data.empty:
                continue
            if data.day.duplicated().any():
                raise ValueError(f"Overlapping evaluation dates for {site} / {stage}")
            y = data.label.to_numpy(dtype=int)
            for block in BLOCK_LENGTHS:
                block_ids, draws = _blocks(data.day.to_numpy(), block, 5000, 23103 + block)
                n_blocks = len(np.unique(block_ids))
                if n_blocks < 3:
                    draws = draws[:0]
                for metric, loss in (("brier", lambda p: (y-p)**2), ("log_loss", lambda p: log_losses(y, p))):
                    reference = loss(data.baseline.to_numpy())
                    for arm in [*ARM_EXTRAS, "validation_selected"]:
                        candidate = loss(data[arm].to_numpy())
                        gain, lo, hi = _mean_and_interval(reference - candidate, block_ids, draws)
                        rows.append({"site": site, "threshold_j": int(data.threshold_j.iloc[0]), "stage": stage,
                                     "arm": arm, "block_days": block, "blocks": n_blocks, "days": len(y),
                                     "positive_72h": int(y.sum()), "negative_72h": int((1-y).sum()),
                                     "metric": metric, "loss": candidate.mean(), "baseline_loss": reference.mean(),
                                     "gain": gain, "gain_ci_low": lo, "gain_ci_high": hi})
    return pd.DataFrame(rows)


def run(output: Path = OUTPUT):
    output.mkdir(exist_ok=True, parents=True)
    forecasts, diagnostics, coverage = [], [], []
    for site, threshold in THRESHOLDS.items():
        field = Fields(load_site(site, threshold, zhaolou_local=True))
        data = field.site.days.sort_values("day").reset_index(drop=True)
        if data.day.duplicated().any():
            raise ValueError(f"Duplicate dates for {site}")
        day = data.day.to_numpy()
        outcomes = future_target(data)
        covered = np.isfinite(outcomes)
        labels = (outcomes > 0).astype(int)
        features = pd.DataFrame([exposure_features(field, int(d)) for d in day])
        data = data.assign(site=site, threshold_j=threshold, count_72h=outcomes,
                           eligible_72h=covered, label=pd.Series(labels).where(covered))
        coverage.append(pd.concat([data, features[list(BASELINE) + list(ARM_EXTRAS['both'])]], axis=1))
        for outer in folds(data):
            fold = purge_fold(outer, day, covered)
            masks = {"train": fold.train, "validation": fold.validation, "test": fold.evaluation}
            status = "fit" if all(len(np.unique(labels[mask])) == 2 for mask in masks.values()) else "insufficient_classes"
            summary = {"site": site, "threshold_j": threshold, "fold": fold.name, "status": status}
            for partition, mask in masks.items():
                summary[f"{partition}_eligible"] = int(mask.sum())
                summary[f"{partition}_positive_72h"] = int(labels[mask].sum())
                summary[f"{partition}_negative_72h"] = int(mask.sum() - labels[mask].sum())
                summary[f"{partition}_original"] = int(getattr(outer, "evaluation" if partition == "test" else partition).sum())
            if status != "fit":
                diagnostics.append(summary)
                continue
            assert day[fold.train].max() + HORIZON-1 < day[fold.validation].min()
            assert day[fold.validation].max() + HORIZON-1 < day[fold.evaluation].min()
            fitted = {arm: fit_arm(features, labels, fold, (*BASELINE, *extras)) for arm, extras in ARM_EXTRAS.items()}
            chosen = min(fitted, key=lambda arm: (round(fitted[arm][0], 12), len(ARM_EXTRAS[arm]), arm))
            test = data[fold.evaluation].copy().assign(fold=fold.name, selection=chosen)
            for arm, (validation, c, p) in fitted.items():
                test[arm] = p[fold.evaluation]
                diagnostics.append(summary | {"arm": arm, "C": c, "validation_log_loss": validation, "selected": arm == chosen})
            test["validation_selected"] = test[chosen]
            forecasts.append(test)
        print(f"Completed {site}: 72-hour coverage {covered.sum()}/{len(day)}", flush=True)
    predictions = pd.concat(forecasts, ignore_index=True)
    pd.concat(coverage, ignore_index=True).to_csv(output / "72h_eligibility.csv", index=False)
    predictions.to_csv(output / "72h_predictions.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "72h_selection.csv", index=False)
    score(predictions).to_csv(output / "72h_summary.csv", index=False)
    protocol = {"horizon_hours": 24*HORIZON, "clock_origin": "北京时间 D 日 00:00", "thresholds_j": THRESHOLDS,
                "historical_window": "[D-9,D) calendar days", "eligibility": "D,D+1,D+2 in same archived phase and all covered",
                "purge": "Last target day strictly before both next-stage cutoffs", "baseline_features": BASELINE,
                "arm_extras": ARM_EXTRAS, "standardization": "training fit only", "selection": "validation log loss",
                "logistic_C_candidates": REGULARIZATION, "bootstrap_block_days": BLOCK_LENGTHS,
                "scoring": "paired losses; positive gain = baseline minus geometry model; absence in 72-hour window is not an onset label"}
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
