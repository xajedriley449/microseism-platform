"""Fit and compare nonnegative daily rate heads on a frozen ConvLSTM."""
import argparse
import csv
import hashlib
import json
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from advance import FACE, WINDOW, advance_features, load_reports
from dataset import START, chronological_split


def fit_rate(features, observed, train):
    """Poisson MLE with a positive background and nonnegative additions."""
    training = features[train]
    active = np.any(training > 0, axis=0)
    active[0] = True
    design = training[:, active]
    observed = observed[train]

    def objective(weights):
        rate = design @ weights
        value = np.mean(rate - observed * np.log(rate))
        grad = design.T @ (1 - observed / rate) / len(rate)
        return value, grad

    lower_bounds = [(1e-4, None)] + [(0, None)] * (design.shape[1] - 1)
    initial = np.zeros(design.shape[1])
    initial[0] = 1
    fitted = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=lower_bounds, options={"ftol": 1e-12, "gtol": 1e-9})
    if not fitted.success:
        raise RuntimeError(f"Count head fitting failed: {fitted.message}")
    weights = np.zeros(features.shape[1])
    weights[active] = fitted.x
    return features @ weights, weights.tolist()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(run_dir, face_path):
    splits = chronological_split()
    base = np.load(run_dir / "baseline_rates.npy")
    counts = np.load(run_dir / "observed_totals.npy")
    dates = [START + timedelta(days=i) for i in range(len(base))]
    previous_three = np.convolve(counts, np.ones(WINDOW), mode="full")[:len(base)-1]
    history = np.r_[0, previous_three] / WINDOW
    train = splits["train"]
    background = np.nan_to_num(base, nan=0.0)
    reports = load_reports(face_path)
    known_release_count = sum(released is not None for _, _, released in reports)
    train_mean = counts[train].mean()
    # One training-mean pseudo-day gives the rolling baseline positive support.
    recent_baseline = (WINDOW * history + train_mean) / (WINDOW + 1)
    series = {"convlstm": base, "train_mean": np.full(len(base), train_mean),
              "recent_3d_smoothed": recent_baseline}
    coefficients = {}
    feature_sets = {}

    def add_model(name, columns):
        design = np.column_stack(list(columns.values()))
        series[name], weights = fit_rate(design, counts, train)
        coefficients[name] = dict(zip(columns, weights))

    add_model("count_history", {"convlstm_scale": background, "recent_count": history})
    for lag, max_gap in ((2, 3), (1, 3), (2, 1)):
        label = f"lag{lag}" if max_gap > 1 else f"lag{lag}_strict"
        speed, covered, used_gap = advance_features(reports, dates, lag, max_gap)
        feature_sets[label] = (speed, covered, used_gap)
        advance = np.nan_to_num(speed, nan=0.0)
        add_model(f"count_history_speed_{label}",
                  {"convlstm_scale": background, "recent_count": history, "advance": advance})
        if lag == 2 and max_gap == 3:
            add_model("count_speed_lag2", {"convlstm_scale": background, "advance": advance})

    with np.load(run_dir / "test_xy.npz") as archive:
        actual = archive["observed_count"]
        expected = archive["expected_count"]
        edges = {key: archive[key] for key in ("target_dates", "x_edges", "y_edges")}
    test = splits["test"]
    if not np.array_equal(actual.sum(axis=(1, 2)), counts[test]):
        raise ValueError("Test grid counts disagree with sample calendar")
    with (run_dir / "test_daily.csv").open(encoding="utf-8", newline="") as file:
        test_rows = list(csv.DictReader(file))
    daily_space_nll = np.array([float(row["position_nll"]) for row in test_rows])
    metrics = []
    for split, indices in splits.items():
        observed = counts[indices]
        for name, values in series.items():
            rate = values[indices]
            count_nll = rate - observed * np.log(rate)
            occurrence_probability = -np.expm1(-rate)
            occurrence = observed > 0
            occurrence_nll = np.where(occurrence, -np.log(occurrence_probability), rate)
            metrics.append({
                "split": split, "model": name,
                "observed_total": int(observed.sum()), "expected_total": float(rate.sum()),
                "daily_mae": float(np.abs(observed - rate).mean()),
                "count_nll_per_day": float(count_nll.mean()),
                "observed_event_days": int(occurrence.sum()),
                "expected_event_days": float(occurrence_probability.sum()),
                "occurrence_brier": float(np.square(occurrence_probability - occurrence).mean()),
                "occurrence_nll_per_day": float(occurrence_nll.mean()),
                "joint_nll_per_day": float((count_nll + daily_space_nll).mean()) if split == "test" else "",
            })
    out = run_dir / "advance"
    out.mkdir(exist_ok=True)
    write_csv(out / "comparison.csv", metrics)
    audit = {}
    for name, (speed, covered, used_gap) in feature_sets.items():
        audit[name] = {}
        for split, indices in splits.items():
            s = speed[indices]
            audit[name][split] = {
                "available_days": int(np.isfinite(s).sum()),
                "positive_days": int((s > 0).sum()),
                "positive_day_dates": [dates[i].isoformat() for i in indices if speed[i] > 0],
                "days_using_interval_mean": int((np.isfinite(s) & used_gap[indices]).sum()),
            }
    days = []
    for split, indices in splits.items():
        for i in indices:
            row = {"split": split, "target_day": dates[i].isoformat(),
                   "observed_count": int(counts[i]), "recent_daily_count": float(history[i])}
            for label, (speed, covered, used_gap) in feature_sets.items():
                row[f"speed_m_per_day_{label}"] = float(speed[i]) if np.isfinite(speed[i]) else ""
                row[f"speed_covered_days_{label}"] = int(covered[i])
                row[f"speed_uses_interval_mean_{label}"] = bool(used_gap[i]) if np.isfinite(speed[i]) else ""
            for name, values in series.items():
                row[f"expected_{name}"] = float(values[i])
                row[f"probability_any_{name}"] = float(-np.expm1(-values[i]))
            days.append(row)
    write_csv(out / "daily.csv", days)
    # Same-day realized advance is an audit of association, never a forecast input.
    chainage = {day: metres for day, metres, _ in reports}
    realized = np.array([chainage.get(day, np.nan) -
                         chainage.get(day - timedelta(days=1), np.nan) for day in dates])
    audit_rows = []
    for split, indices in splits.items():
        change = realized[indices]
        observed = counts[indices]
        for status, mask in (("positive", change > 0), ("zero", change == 0),
                             ("unknown_or_correction", ~np.isfinite(change) | (change < 0))):
            audit_rows.append({"split": split, "same_day_advance_status": status,
                               "days": int(mask.sum()), "events": int(observed[mask].sum()),
                               "days_with_events": int((observed[mask] > 0).sum())})
    write_csv(out / "retrospective_same_day.csv", audit_rows)
    metadata = {
        "same_day_advance": "Retrospective association only; excluded from all forecasts",
        "face_sha256": hashlib.sha256(face_path.read_bytes()).hexdigest(),
        "valid_reports": len(reports), "reports_with_release_timestamp": known_release_count,
        "count_head_fit": "Train-only nonnegative Poisson head on shared frozen ConvLSTM forecasts; validation chose the backbone checkpoint",
        "unknown_speed": "No advance contribution; unknown stays blank in daily.csv",
        "history_window_days": WINDOW, "speed_window_days": WINDOW,
        "rolling_baseline_prior_days": 1,
        "coefficients": coefficients, "feature_audit": audit,
        "spatial_comparison": "All variants share the same normalized XY probability map each day",
    }
    (out / "comparison.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    spatial = (expected / base[test, None, None]).astype(np.float32)
    np.savez_compressed(out / "test_xy_advance.npz", **edges, observed_count=actual,
                        model_names=list(series), daily_expected=np.array([v[test] for v in series.values()]),
                        position_probability=spatial)
    plot_results(out, dates, test, counts, series, feature_sets["lag2"][0])
    for row in metrics:
        if row["split"] == "test":
            print(f"{row['model']:28s} total={row['expected_total']:6.2f}  "
                  f"MAE={row['daily_mae']:.3f}  count NLL={row['count_nll_per_day']:.3f}")
    return out


def plot_results(out, dates, test, counts, series, speed):
    dates = [dates[i] for i in test]
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 1]},
                                       layout="constrained")
    upper.bar(dates, counts[test], color="#dce6f0", label="Observed catalogue", width=.8)
    for name, color, style, label in (
        ("convlstm", "#666666", "-", "Original ConvLSTM"),
        ("recent_3d_smoothed", "#40724f", "-.", "3-day rolling baseline"),
        ("count_history", "#2377a4", "-", "Recent counts"),
        ("count_history_speed_lag2", "#0d293c", ":", "Recent counts + D−2 advance"),
        ("count_speed_lag2", "#ba541f", "--", "D−2 advance only"),
    ):
        upper.plot(dates, series[name][test], color=color, ls=style, lw=2, label=label)
    upper.set_ylabel("Events per day")
    upper.legend(ncols=2, loc="upper left", frameon=False)
    lower.plot(dates, speed[test], color="#ba541f", marker="o", ms=3)
    lower.set_ylabel("Advance (m/day)")
    lower.set_xlabel("Forecast date in 2022 (Beijing time)")
    lower.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    lower.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    for axis in (upper, lower):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("6306 test period  |  advance features use reports through D-2")
    fig.savefig(out / "test_advance.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--face", type=Path, default=FACE)
    args = parser.parse_args()
    compare(args.run_dir, args.face)
