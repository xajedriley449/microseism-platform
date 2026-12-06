"""Check paired scores and summarize sensitivity by predeclared mining conditions."""

from collections import defaultdict
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
PROJECT = WORKSPACE / "chazhi_6306_new6"
CACHE = WORKSPACE / "dongtan_multilevel_coupling_20261205/coupling/results_convgru"
RESULTS = HERE / "results"
LABELS = {"no_front": "去掉动态前缘", "no_production": "去掉生产日报特征",
          "no_mining": "去掉全部采动", "no_strata": "去掉170号孔层序"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def save(path, values):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=values[0])
        writer.writeheader()
        writer.writerows(values)


def information_groups():
    path = PROJECT / "results/strict_d2_history_100j_v1/protocol.json"
    setup = json.loads(path.read_text(encoding="utf-8"))["training_setup"]
    reports = {row["source_day"]: row for row in rows(PROJECT / "data/reference/production_daily.csv")}
    records = []
    groups = {}
    for item in json.loads((CACHE / "cohort.json").read_text(encoding="utf-8")):
        target_day = date.fromisoformat(item["date"])
        cutoff = str(target_day - timedelta(days=2))
        report = reports.get(cutoff, {})
        advance, front = "unknown", None
        if report.get("advance_valid") == "1":
            advance = "positive" if float(report["advance_m"]) > 0 else "zero"
        if report.get("chainage_valid") == "1":
            front = float(report["cumulative_m"]) + setup["offset_m"]
        for event in item["events"]:
            distance = None if front is None else event["position_zyx"][2] - front
            proximity = "unknown" if distance is None else ("within_80m" if abs(distance) <= 80 else "beyond_80m")
            groups[event["event_id"]] = {"D−2 reported advance": advance, "absolute distance to D−2 front": proximity}
            records.append({"split": item["split"], "date": item["date"], "D_minus_2": cutoff,
                            "event_id": event["event_id"], "band": event["band"], "reported_advance_group": advance,
                            "front_distance_m": distance, "front_distance_group": proximity})
    assert len(groups) == len(records) == 185
    save(HERE / "起报日信息分组.csv", records)
    return groups


def audit_scores(groups):
    events = defaultdict(dict)
    for row in rows(RESULTS / "event_scores.csv"):
        key = row["split"], row["model"]
        assert row["event_id"] not in events[key]
        events[key][row["event_id"]] = row
    assert len(events) == 15
    expected = {"validation": 36, "evaluation": 139, "extension": 10}
    for (split, model), pairs in events.items():
        assert len(pairs) == expected[split] and pairs.keys() == events[split, "full"].keys()
    summary = rows(RESULTS / "summary.csv")
    for item in summary:
        members = events[item["split"], item["model"]].values()
        if item["energy_group"] != "C+D":
            band = "2" if item["energy_group"] == "C" else "3"
            members = [row for row in members if row["band"] == band]
        assert len(members) == int(item["events"])
        assert np.isclose(np.mean([float(row["nll"]) for row in members]), float(item["density_nll"]), atol=1e-12)
        for budget in (1, 5):
            key = f"hit_{budget}pct"
            assert sum(int(row[key]) for row in members) == int(item[key])
    results = []
    for split in ("evaluation", "extension"):
        baseline = events[split, "full"]
        for model in LABELS:
            selected = events[split, model]
            deltas = defaultdict(list)
            for event_id, comparison in selected.items():
                for key, group in groups[event_id].items():
                    deltas[key, group].append(float(comparison["nll"]) - float(baseline[event_id]["nll"]))
            for (key, group), values in sorted(deltas.items()):
                results.append({"split": split, "removed_input_group": model, "stratifier": key, "group": group,
                                "events": len(values), "mean_delta_no_factor_minus_full": np.mean(values)})
    save(RESULTS / "起报日前缘和进尺分层.csv", results)


def plot_main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    paired = {row["model"]: row for row in rows(RESULTS / "paired_month_blocks.csv")
              if row["split"] == "evaluation" and row["energy_group"] == "C+D"}
    assert paired.keys() == LABELS.keys()
    fig, (score, coverage) = plt.subplots(1, 2, figsize=(10.5, 3.5), sharey=True, width_ratios=(1.25, 1))
    pos = np.arange(len(LABELS))
    estimates = np.array([float(paired[name]["delta_no_factor_minus_full"]) for name in LABELS])
    lower = np.array([float(paired[name]["q025"]) for name in LABELS])
    upper = np.array([float(paired[name]["q975"]) for name in LABELS])
    score.errorbar(estimates, pos, xerr=(estimates - lower, upper - estimates), fmt="o", capsize=3, color="#215878")
    score.set_yticks(pos, LABELS.values())
    score.invert_yaxis()
    score.set_xlabel("移除组 − 完整组的密度 NLL / 震")
    for budget, offset, style, color in ((1, -0.1, "o", "#215878"), (5, 0.1, "s", "#b76035")):
        counts = [int(paired[name][f"delta_hit_{budget}pct"]) for name in LABELS]
        coverage.scatter(counts, pos + offset, marker=style, color=color, label=f"前 {budget}% 体积")
    coverage.set_xlabel("移除组 − 完整组的命中数")
    coverage.legend(loc="upper right", frameon=False, fontsize=8)
    for axis in (score, coverage):
        axis.axvline(0, linestyle="--", color="#8d969c", linewidth=0.8)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    fig.suptitle("6306 严格 D−2 环境信息消融（139 起 C+D 事件）", fontsize=13)
    fig.text(0.59, 0.025, "各组按同一协议重训，横线为有震月份分块 95% 配对区间。", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .92))
    fig.savefig(RESULTS / "6306严格环境信息消融.png", dpi=280, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    membership = information_groups()
    if "--inputs-only" not in sys.argv:
        audit_scores(membership)
        plot_main()
