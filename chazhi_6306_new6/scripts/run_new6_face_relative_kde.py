"""Compare fixed and workface-relative historical KDE on the canonical XYZ grid."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date, timedelta

import run_new6_kde_matched_ablation as kde
from plot_aligned_budget_coverage import score_field

import numpy as np


TASK = "new6_face_relative_kde_v1"
OUT = kde.ROOT / "results" / TASK
PRODUCTION = kde.ROOT / "data/reference/production_daily.csv"
SELECTION = kde.OUT / "selection.json"
SAVED_SCORES = kde.ROOT / "results/new6_thesis_budget_coverage_v1/event_metrics.csv"
AVAILABILITY = kde.ROOT / "config/mining_fusion.json"
REPORT_LAG = 2
BUDGETS = (0.01, 0.025, 0.05, 0.10)
KEY = ("split", "date", "source_row", "event_id", "budget")
SHIFT = "KDE_AB_face_Dminus2"
FIXED = "KDE_AB"
METRICS = ("density_nll", "hit", "distance_m")


def valid_reports():
    rows = kde.read_csv(PRODUCTION)
    reports = {date.fromisoformat(row["source_day"]): row for row in rows}
    assert len(reports) == len(rows)
    return {
        day: row for day, row in reports.items()
        if row["chainage_valid"] == "1" and np.isfinite(float(row["cumulative_m"]))
    }


def translated_history(target, source, catalog, reports):
    # X is measured along the advance axis. The constant CAD offset cancels
    # between two dates, so only the original reported chainages are needed.
    target_report_day = target - timedelta(days=REPORT_LAG)
    target_report = reports.get(target_report_day)
    blocks, trace = [], []
    for age in range(1, kde.LOOKBACK + 1):
        history_day = target - timedelta(days=age)
        history_report_day = history_day - timedelta(days=REPORT_LAG)
        assert history_report_day < target_report_day < target
        history_report = reports.get(history_report_day)
        points = np.asarray(catalog.get((np.datetime64(history_day), source), ()), dtype=float).reshape(-1, 3)
        shift = 0.0
        if target_report is not None and history_report is not None:
            shift = float(target_report["cumulative_m"]) - float(history_report["cumulative_m"])
        points[:, 2] += shift
        blocks.append(points)
        trace.append({
            "date": str(target), "history_day": str(history_day), "history_events": len(points),
            "target_report_day": str(target_report_day),
            "target_source_rows": target_report["source_rows"] if target_report else "",
            "target_cumulative_m": target_report["cumulative_m"] if target_report else "",
            "history_report_day": str(history_report_day),
            "history_source_rows": history_report["source_rows"] if history_report else "",
            "history_cumulative_m": history_report["cumulative_m"] if history_report else "",
            "missing_report_fallback": target_report is None or history_report is None,
            "shift_m": shift,
        })
    return np.concatenate(blocks), trace


def saved_scores():
    stored = {}
    for row in kde.read_csv(SAVED_SCORES):
        if row["view"] != "XYZ" or row["method"] not in (FIXED, "T") or float(row["budget"]) not in BUDGETS:
            continue
        for col in ("budget", "realized_budget", "density_nll", "distance_m"):
            row[col] = float(row[col])
        for col in ("energy_band", "hit"):
            row[col] = int(row[col])
        key = (row["method"], *(row[col] for col in KEY))
        assert key not in stored
        stored[key] = row
    return stored


def score_xyz(points, candidate, targets, axes, measures_by_view):
    volume = measures_by_view["XYZ"]
    masses = kde.kernel_axes(points, axes[::-1], candidate)
    field = kde.dense_mass(masses, volume)
    assert np.isfinite(field).all() and field.min() >= 0 and abs(float(field.sum()) - 1.0) < 1e-10
    indices = np.asarray([kde.event_index(row, "XYZ") for row in targets])
    sparse = kde.cell_mass_at_events(masses, indices, volume)
    assert np.max(np.abs(field[tuple(indices.T)] - sparse)) < 1e-12
    return [
        row for row in score_field(field, targets, SHIFT, axes, measures_by_view)
        if row["view"] == "XYZ" and row["budget"] in BUDGETS
    ]


def paired_intervals(rows, contrasts=((SHIFT, FIXED), ("T", SHIFT))):
    expected = {name for pair in contrasts for name in pair}
    groups = defaultdict(dict)
    for row in rows:
        if row["method"] not in expected:
            continue
        key = tuple(row[col] for col in KEY)
        assert row["method"] not in groups[key]
        groups[key][row["method"]] = row
    diffs = defaultdict(list)
    for (split, day, _, _, budget), methods in groups.items():
        assert set(methods) == expected
        for left, right in contrasts:
            assert methods[left]["energy_band"] == methods[right]["energy_band"]
            diffs[split, budget, left, right].append((day[:7], [methods[left][col] - methods[right][col] for col in METRICS]))

    rng = np.random.default_rng(kde.BOOTSTRAP_SEED)
    results = []
    for split, bounds in {"validation": ("2022-01", "2023-01"), "evaluation": ("2023-01", "2024-02")}.items():
        months = np.arange(*map(np.datetime64, bounds), np.timedelta64(1, "M"))
        month_index = {str(month): i for i, month in enumerate(months)}
        draws = rng.integers(len(months), size=(kde.RESAMPLES, len(months)))
        for (group_split, budget, left, right), group in sorted(diffs.items()):
            if group_split != split:
                continue
            days, values = zip(*group, strict=True)
            labels = [month_index[day] for day in days]
            counts = np.bincount(labels, minlength=len(months))[draws].sum(axis=1)
            valid = counts > 0
            for metric, differences in zip(METRICS, np.asarray(values).T, strict=True):
                sums = np.bincount(labels, weights=differences, minlength=len(months))
                means = sums[draws[valid]].sum(axis=1) / counts[valid]
                lo, hi = np.quantile(means, (0.025, 0.975))
                results.append({
                    "split": split, "budget": budget, "method": left, "reference": right, "metric": metric,
                    "events": len(group), "mean_difference": float(differences.mean()),
                    "q025": float(lo), "q975": float(hi), "valid_draws": int(valid.sum()),
                })
    return results


def write_report(summary, intervals, day_support):
    rows = {(r["split"], r["method"], r["budget"]): r for r in summary if r["subset"] == "CD"}
    lines = [
        "# 东滩 6306 工作面相对坐标 KDE 对照", "",
        "以北京时间目标日 00:00 为发行时点。固定和相对坐标 KDE 均使用前九日 A+B 事件，"
        "沿用验证期已选定的 XY 40 m、Z 80 m 带宽。相对坐标 KDE 沿 X 平移核中心，"
        "位移取目标日和历史事件日各自 D−2 的有效日报累计进尺之差。所需日报缺失时对应历史点保留原坐标。", "",
        "日报的历史发布时间待核实，因此 D−2 是回测中的可用性假设。T 来自含目标日生产实绩的已存三种子集成。"
        "两种 KDE 的直接配对检验坐标平移的影响。T 提供既有条件预测参照。两个时期均沿用已有研究日期。", "",
    ]
    for split, label in (("validation", "验证期"), ("evaluation", "评价期")):
        lines.extend([
            f"## {label}", "",
            "| 方法 | XYZ 密度 NLL | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 | 5% 全事件均距 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for method in (FIXED, SHIFT, "T"):
            marks = [rows[split, method, budget] for budget in BUDGETS]
            hits = " | ".join(f"{r['hits']}/{r['events']}" for r in marks)
            lines.append(f"| {method} | {marks[0]['density_nll']:.4f} | {hits} | {marks[2]['mean_distance_m']:.2f} m |")
        delta = next(r for r in intervals if (r["split"], r["budget"], r["method"], r["metric"]) == (
            split, 0.05, SHIFT, "density_nll",
        ))
        support = [d for d in day_support if d["split"] == split]
        shift = [d["max_abs_shift_m"] for d in support]
        lines.extend([
            "", f"相对坐标减固定坐标的每事件密度 NLL 差为 {delta['mean_difference']:+.4f}，"
            f"月块 95% 区间为 [{delta['q025']:+.4f}, {delta['q975']:+.4f}]。"
            f"有实际平移的日期为 {sum(x > 0 for x in shift)}/{len(shift)} 天，每日最大平移的中位数为 "
            f"{np.median(shift):.2f} m，全期最大为 {max(shift):.2f} m。", "",
        ])
    lines.append("逐事件分数、月块区间和日报行号分别见 `event_metrics.csv`、`monthly_bootstrap.csv`、`shift_inputs.csv`。")
    (OUT / "阶段小结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run the statistical comparison")
    if not parser.parse_args().run:
        parser.print_help()
        return

    OUT.mkdir(parents=True, exist_ok=True)
    protected = (kde.DOMAIN, kde.EVENTS, kde.CANONICAL, PRODUCTION, SELECTION, SAVED_SCORES, AVAILABILITY)
    hashes = {str(p.relative_to(kde.ROOT)): kde.sha256(p) for p in protected}
    selected = json.loads(SELECTION.read_text(encoding="utf-8"))
    assert selected["selection_split"] == "validation" and selected["evaluation_scores_used_for_selection"] is False
    candidate = kde.Candidate(**selected["selected_global"])
    assert candidate == kde.Candidate("AB", 40, 80)
    kde.write_json(OUT / "protocol.json", {
        "task": TASK, "catalog_history_days": 9, "forecast_issue": "D 00:00 Asia/Shanghai",
        "report_lag_days_assumed": REPORT_LAG, "position": "raw reported cumulative metres with chainage_valid=1",
        "transport": "x + chainage(D−2) − chainage(history_day−2)", "missing_report": "zero shift for affected history points",
        "available_at_verified": False, "candidate": selected["selected_global"], "budget_fractions": BUDGETS,
        "anchor_scores": "T is the stored three-seed ensemble with target-day realized mining covariates",
        "selection": "frozen static KDE validation choice; no new bandwidth or displacement tuning",
        "prior_evaluation_use": "retrospective exploratory", "source_sha256": hashes, "training_runs": 0,
    })
    axes = kde.domain_axes(kde.DOMAIN)
    measures_by_view = kde.measures(*axes)
    catalog = kde.catalog_by_date(axes[::-1])
    reports = valid_reports()
    saved = saved_scores()
    rows, trace, day_support = [], [], []
    for split in kde.EXPECTED:
        targets_by_day = kde.target_events(split, axes[::-1])
        for index, (day, targets) in enumerate(sorted(targets_by_day.items()), start=1):
            points, sources = translated_history(date.fromisoformat(day), candidate.source, catalog, reports)
            nonempty = [r for r in sources if r["history_events"]]
            largest = max((abs(r["shift_m"]) for r in nonempty), default=0.0)
            day_support.append({
                "split": split, "date": day, "target_events": len(targets), "history_events": len(points),
                "max_abs_shift_m": largest,
                "fallback_events": sum(r["history_events"] for r in nonempty if r["missing_report_fallback"]),
            })
            trace.extend({"split": split, **r} for r in sources)
            shifted = score_xyz(points, candidate, targets, axes, measures_by_view)
            assert len(shifted) == len(targets) * len(BUDGETS)
            for row in shifted:
                key = tuple(row[col] for col in KEY)
                fixed, t = (saved.pop((method, *key)) for method in (FIXED, "T"))
                if largest == 0:
                    assert all(abs(row[col] - fixed[col]) < 1e-9 for col in METRICS), key
                rows.extend((fixed, row, t))
            if index == 1 or index % 20 == 0 or index == len(targets_by_day):
                print(f"{split}: {index}/{len(targets_by_day)} event days", flush=True)

    assert not saved
    assert hashes == {str(p.relative_to(kde.ROOT)): kde.sha256(p) for p in protected}
    summary, intervals = kde.summarize(rows), paired_intervals(rows)
    kde.write_csv(OUT / "event_metrics.csv", rows)
    kde.write_csv(OUT / "summary_metrics.csv", summary)
    kde.write_csv(OUT / "monthly_bootstrap.csv", intervals)
    kde.write_csv(OUT / "shift_inputs.csv", trace)
    kde.write_csv(OUT / "history_support.csv", day_support)
    write_report(summary, intervals, day_support)
    kde.write_json(OUT / "completion.json", {
        "status": "completed_and_verified", "event_metric_rows": len(rows), "target_event_days": len(day_support),
        "training_runs": 0, "neural_forward_passes": 0, "source_files_unchanged": True,
        "all_target_events_paired": True, "sparse_and_dense_mass_agree": True,
        "zero_shift_reproduces_saved_fixed_kde": True,
        "missing_report_fallback_events_across_windows": sum(r["fallback_events"] for r in day_support),
    })
    print(OUT)


if __name__ == "__main__":
    main()
