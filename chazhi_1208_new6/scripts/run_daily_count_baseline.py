"""Run the 6306-style constant and nine-day-history count references on 1208."""

from collections import defaultdict
from datetime import date
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from catalog import ROOT, days_between, read_csv, read_json, sha256
from prepare_inputs import dump, write_csv


OUT = ROOT / "results/new6_daily_count_baseline_v1"


def metric_summary(predictions):
    groups = defaultdict(list)
    for row in predictions:
        groups[(row["split"], row["method"])].append(row)
    result = []
    for (split, method), rows in groups.items():
        truth = np.array([r["n_cd"] for r in rows])
        mu = np.array([r["mu"] for r in rows])
        mse = float(np.mean((mu - truth) ** 2))
        nll = mu - truth * np.log(mu) + np.array([math.lgamma(n + 1) for n in truth])
        result.append({"split": split, "method": method, "seed": "NA", "days": len(rows),
                       "events": int(truth.sum()), "active_days": int((truth > 0).sum()),
                       "nll": float(nll.mean()), "mae": float(np.mean(np.abs(mu - truth))), "mse": mse,
                       "rmse": math.sqrt(mse), "brier": float(np.mean((-np.expm1(-mu) - (truth > 0)) ** 2)),
                       "mean_mu": float(mu.mean()), "mean_truth": float(truth.mean()), "mean_bias": float((mu - truth).mean())})
    return result


def plot_daily(path, predictions):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 5.2), sharey=True)
    for ax, split, label in zip(axes, ("validation", "evaluation"), ("6 月验证段", "7 月评价段")):
        history = [row for row in predictions if row["split"] == split and row["method"] == "history9"]
        constant = [row for row in predictions if row["split"] == split and row["method"] == "constant"]
        dates = [date.fromisoformat(row["date"]) for row in history]
        ax.vlines(dates, 0, [row["n_cd"] for row in history], color="#778892", linewidth=1.3, label="目录 C+D 次数")
        ax.scatter(dates, [row["n_cd"] for row in history], s=11, color="#778892", zorder=4)
        ax.plot(dates, [row["mu"] for row in history], color="#17707b", linewidth=1.8, label="前 9 日均值")
        ax.plot(dates, [row["mu"] for row in constant], color="#be5d31", linestyle="--", linewidth=1.4, label="固定均值")
        ax.set_title(f"{label}  ·  {len(history)} 日", loc="left", fontsize=11)
        ax.set_ylabel("C+D 次数")
        ax.grid(axis="y", color="#dce4ea", alpha=.8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.suptitle("石拉乌素 1208 自然日计数基线", x=.095, ha="left", fontsize=18, fontweight="bold")
    axes[0].legend(loc="upper right", ncols=3, frameon=False, fontsize=9)
    fig.text(.095, .022, "2023 年连续目录窗口，固定均值取 3–5 月，历史均值仅使用目标日前 9 个日历日。", fontsize=9, color="#4b6574")
    fig.tight_layout(rect=(.045, .062, .977, .925))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    protocol = read_json(ROOT / "config/methods.json")["daily_count_baseline"]
    domain = read_json(ROOT / "config/domain.json")
    source = ROOT / "data/source/daily_catalog.csv"
    catalogue = {row["date"]: row for row in read_csv(source)}
    calendar = days_between(*protocol["calendar"])
    history_days = domain["history"]["lookback_days"]
    epsilon = protocol["probability_rate_epsilon"]
    if any(catalogue[day]["n_cd"] == "" or catalogue[day]["catalog_status"] != "catalog_has_records" for day in calendar):
        raise ValueError("This exploratory baseline requires the predeclared record-present interval")
    truth = {day: int(catalogue[day]["n_cd"]) for day in calendar}
    reference = [truth[day] for day in calendar if day <= protocol["reference_end"]]
    fixed_mean = max(float(np.mean(reference)), epsilon)
    predictions = []
    for index, day in enumerate(calendar):
        if day <= protocol["reference_end"]:
            continue
        split = "validation" if day <= protocol["validation_end"] else "evaluation"
        history = calendar[index-history_days:index]
        assert len(history) == history_days and history[-1] < day
        prior = float(np.mean([truth[d] for d in history])) + epsilon
        for method, mu in (("constant", fixed_mean), ("history9", prior)):
            predictions.append({"split": split, "date": day, "method": method, "seed": "NA", "n_cd": truth[day], "mu": mu,
                                "history_first_date": history[0] if method == "history9" else calendar[0],
                                "history_last_date": history[-1] if method == "history9" else protocol["reference_end"]})
    assert len({(r["date"], r["method"]) for r in predictions}) == len(predictions)
    metrics = metric_summary(predictions)
    write_csv(OUT / "daily_predictions.csv", list(predictions[0]), predictions)
    write_csv(OUT / "count_metrics.csv", list(metrics[0]), metrics)
    figure = OUT / "figures/1208_daily_count_baseline.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    plot_daily(figure, predictions)
    dump(OUT / "protocol.json", {**protocol, "data_sha256": sha256(source), "lookback_days": history_days,
                                 "scope_detail": "Catalogue-positive days; counts compare the full 1208 export before spatial filtering."})
    dump(OUT / "numeric_checks.json", {"reference_days": len(reference), "fixed_mean": fixed_mean,
                                       "evaluation_dates": len({p["date"] for p in predictions if p["split"] == "evaluation"}),
                                       "target_days_by_split": {key: len({p["date"] for p in predictions if p["split"] == key})
                                                                for key in ("validation", "evaluation")},
                                       "report_cd_match_days_by_split": {key: len({p["date"] for p in predictions
                                                                             if p["split"] == key and catalogue[p["date"]]["sos_matches_cd"] == "True"})
                                                                        for key in ("validation", "evaluation")},
                                       "chronological_inputs_verified": all(r["history_last_date"] < r["date"] for r in predictions),
                                       "neural_forwards": 0, "optimizer_steps": 0})
    print(f"Wrote {len(predictions)} predictions to {OUT}")


if __name__ == "__main__":
    main()
