"""Replay the frozen 6306 KDE mixture with more conservative target report lags."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

import run_dual_clock_kde as clock
import run_kde_fusion as fusion

kde = clock.kde
OUT = clock.HERE / "results/kde_report_lag_v1"
FUSION_ARCHIVE = fusion.OUT / "event_metrics.csv"
LAGS = (2, 3, 7)
METHODS = {lag: f"KDE_mix_25_Dminus{lag}" for lag in LAGS}
CONTRASTS = (
    (METHODS[2], fusion.RECENT),
    (METHODS[3], METHODS[2]),
    (METHODS[7], METHODS[2]),
    (METHODS[3], fusion.RECENT),
    (METHODS[7], fusion.RECENT),
)
LABELS = {fusion.RECENT: "近期等权 KDE", **{method: f"75/25 融合 D−{lag}" for lag, method in METHODS.items()}}
PERIODS = {"validation": "验证期", "evaluation": "历史评价期"}


def pair_counts(rows):
    grouped = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in fusion.KEYS)
        assert row["method"] not in grouped[key]
        grouped[key][row["method"]] = row["hit"]
    totals = defaultdict(list)
    for (split, _day, _row, _event, budget), hits in grouped.items():
        assert set(hits) == set(LABELS)
        for method, reference in CONTRASTS:
            totals[split, budget, method, reference].append(hits[method] - hits[reference])
    return [
        {
            "split": split, "budget": budget, "method": method, "reference": reference,
            "events": len(diffs), "gained_hits": diffs.count(1), "lost_hits": diffs.count(-1),
            "net_hits": sum(diffs),
        }
        for (split, budget, method, reference), diffs in sorted(totals.items())
    ]


def assert_scores(recomputed, archived):
    assert len(recomputed) == len(archived)
    for fresh, saved in zip(recomputed, archived, strict=True):
        assert all(fresh[field] == saved[field] for field in (*fusion.KEYS, "hit", "energy_band"))
        np.testing.assert_allclose(
            [fresh[field] for field in ("density_nll", "distance_m", "realized_budget")],
            [saved[field] for field in ("density_nll", "distance_m", "realized_budget")],
            rtol=0, atol=1e-10,
        )


def report(summary, intervals, pairs, trace):
    metrics = {
        (r["split"], r["method"], r["budget"]): r for r in summary if r["subset"] == "CD"
    }
    interval_by_key = {(r["split"], r["method"], r["reference"], r["budget"], r["metric"]): r for r in intervals}
    pair_by_key = {(r["split"], r["method"], r["reference"], r["budget"]): r for r in pairs}
    lines = [
        "# 东滩 6306 目标日报滞后敏感性",
        "",
        "固定近期九日固定坐标 A+B KDE、513 个训练期 C+D 事件及其 D−2 日报锚点，"
        "两组 KDE 均使用水平 40 m / 垂向 80 m 带宽，按近期 75% / 长期 25% 混合。"
        "本次只替换目标日长期 KDE 对齐所用的日报日期。"
        "D−3 和 D−7 都读取指定日期，缺有效日报时使用同训练样本的固定坐标长期场。"
        "两种滞后用于敏感性检查，保留 D−2 基线。"
        "事件依连续坐标对齐键配对，空间覆盖按完整 XYZ 域内真实体素体积计算。"
        "目标日起始时点为北京时间 00:00，历史日报发布时间待核实。"
        "分析复用历史研究时段，空间评分以域内 C+D 事件（能量至少 10,000 J）为条件。",
        "",
        "## 日报覆盖与位移",
        "",
        "| 时期 | 目标日报 | 评分日 | C+D 事件 | 缺报回退日 / 事件 | 进尺与 D−2 相同日 | 比 D−2 少的累计进尺，中位数 [最小, 最大] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split, label in PERIODS.items():
        for lag in LAGS:
            days = [r for r in trace if r["split"] == split and r["lag_days"] == lag]
            offsets = [r["Dminus2_minus_lag_m"] for r in days if r["Dminus2_minus_lag_m"] is not None]
            fallback = [r for r in days if r["absolute_fallback"]]
            shift = f"{np.median(offsets):.2f} [{min(offsets):.2f}, {max(offsets):.2f}] m" if offsets else "—"
            lines.append(
                f"| {label} | D−{lag} | {len(days)} | {sum(r['target_events'] for r in days)} | "
                f"{len(fallback)} / {sum(r['target_events'] for r in fallback)} | "
                f"{sum(x == 0.0 for x in offsets)} | {shift} |"
            )
    for split, label in PERIODS.items():
        lines.extend([
            "", f"## {label}", "",
            "| 方法 | XYZ 密度 NLL | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for method, method_label in LABELS.items():
            scores = [metrics[split, method, budget] for budget in clock.BUDGETS]
            hits = " | ".join(f"{r['hits']}/{r['events']}" for r in scores)
            lines.append(f"| {method_label} | {scores[0]['density_nll']:.6f} | {hits} |")
        lines.extend([
            "",
            "| 逐事件配对 | Δ NLL [月块 95% 区间] | 1% 增/减 | 2.5% 增/减 | 5% 增/减 | 10% 增/减 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for method, reference in CONTRASTS:
            delta = interval_by_key[split, method, reference, 0.05, "density_nll"]
            comparisons = [pair_by_key[split, method, reference, budget] for budget in clock.BUDGETS]
            hit_changes = " | ".join(f"{r['gained_hits']}/{r['lost_hits']}" for r in comparisons)
            lines.append(
                f"| {LABELS[method]} 相对 {LABELS[reference]} | {delta['mean_difference']:+.6f} "
                f"[{delta['q025']:+.6f}, {delta['q975']:+.6f}] | {hit_changes} |"
            )
    lines.extend([
        "",
        "月块区间重采样整月并按事件加权，含零事件月份，舍弃抽中零事件的重复样本。"
        "验证期 36 个事件来自 3 个月，历史评价期 139 个事件来自 9 个月。"
        "以上汇报配对点估计和描述性区间，各预算命中率差区间与距离结果见 monthly_bootstrap.csv。",
        "",
        "在实验专用目录执行复现命令。",
        "",
        "    D:/ProgramData/miniconda3/envs/env2/python.exe -B run_kde_report_lag.py --run",
    ])
    (OUT / "阶段小结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(common, priors):
    window_protocol = priors.OUT / "protocol.json"
    selection_path = fusion.OUT / "selection.json"
    inputs = (
        FUSION_ARCHIVE, selection_path, window_protocol, kde.DOMAIN, kde.EVENTS, kde.CANONICAL,
        common.PRODUCTION, common.SELECTION, Path(kde.__file__), Path(common.__file__), Path(priors.__file__),
        Path(fusion.__file__), Path(clock.__file__),
        fusion.OLD / "scripts/plot_aligned_budget_coverage.py", fusion.OLD / "src/spatial_metric_repair.py",
    )
    hashes = {path.relative_to(fusion.ROOT.parent).as_posix(): kde.sha256(path) for path in inputs}
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    assert selection["selected_weight_long"] == 0.25 and selection["evaluation_scores_used"] is False
    recent = kde.Candidate(**json.loads(common.SELECTION.read_text(encoding="utf-8"))["selected_global"])
    prior = json.loads(window_protocol.read_text(encoding="utf-8"))
    long = kde.Candidate("CD", **prior["candidate"])
    assert recent == kde.Candidate("AB", 40, 80) and long == kde.Candidate("CD", 40, 80)
    assert common.REPORT_LAG == 2
    kde.write_json(OUT / "protocol.json", {
        "target_report_lags_days": LAGS, "training_report_lag_days": common.REPORT_LAG,
        "target_issue": "D 00:00 Asia/Shanghai", "report_lookup": "exact calendar day",
        "fallback": "fixed XYZ training CD field with the same cohort, if target report unavailable",
        "selection": "existing validation selection only; fixed weights and bandwidths; no lag selection",
        "recent": {"source": "AB", "lookback_days": 9, "sigma_xy_m": 40, "sigma_z_m": 80},
        "long": prior["candidate"], "long_training_window": prior["prior_event_window"],
        "long_weight": selection["selected_weight_long"], "uniform_background": kde.BACKGROUND,
        "budgets": clock.BUDGETS, "volume_budget_rule": "stable descending density, smallest whole-cell prefix reaching budget",
        "splits": clock.SPLITS, "split_end_dates_exclusive": True,
        "previously_explored_periods": True, "report_release_timestamps_verified": False,
        "pair_key": fusion.KEYS, "bootstrap_seed": kde.BOOTSTRAP_SEED, "bootstrap_draws": kde.RESAMPLES,
        "bootstrap_unit": "calendar month including zero-event months; discard draws without target events",
        "contrasts": CONTRASTS, "source_sha256": hashes,
    })
    axes = kde.domain_axes(kde.DOMAIN)
    volume = kde.measures(*axes)["XYZ"]
    axes_zyx = axes[::-1]
    reports = common.valid_reports()
    points, training_chainages, support = priors.training_pool(
        axes, reports, *map(date.fromisoformat, prior["prior_event_window"]),
    )
    assert len(points) == 513 and len(support) == 516
    relative_x = points[:, 2] - training_chainages
    grid = priors.KernelGrid(points, axes_zyx, volume, long)
    catalog = kde.catalog_by_date(axes_zyx)
    archived = fusion.read_reference(kde, FUSION_ARCHIVE, {fusion.RECENT, selection["selected_method"]})
    targets = {split: kde.target_events(split, axes_zyx) for split in PERIODS}
    all_indices = np.array([kde.event_index(r, "XYZ") for days in targets.values() for rows in days.values() for r in rows])

    def long_points(chainage):
        if chainage is None:
            return points
        shifted = points.copy()
        shifted[:, 2] = relative_x + chainage
        return shifted

    @lru_cache(maxsize=3)
    def long_field(chainage):
        return grid.field(long_points(chainage), all_indices)

    results, trace = [], []
    dense_days = defaultdict(int)
    max_archive_error = 0.0
    for split, days in targets.items():
        for number, (day, events) in enumerate(sorted(days.items()), start=1):
            indices = np.array([kde.event_index(row, "XYZ") for row in events])
            recent_kernels = kde.kernel_axes(kde.history(day, recent.source, catalog), axes_zyx, recent)
            recent_at_events = kde.cell_mass_at_events(recent_kernels, indices, volume)
            recent_saved, d2_saved = [], []
            target_date = date.fromisoformat(day)
            assert target_date > date.fromisoformat(prior["prior_event_window"][1])
            d2_report = reports[target_date - timedelta(days=2)]
            d2_chainage = float(d2_report["cumulative_m"])
            for event, mass, idx in zip(events, recent_at_events, indices, strict=True):
                for budget in clock.BUDGETS:
                    key = (split, day, event["source_row"], event["event_id"], budget)
                    record = archived.pop((fusion.RECENT, *key))
                    err = abs(record["density_nll"] + np.log(mass / volume[tuple(idx)]))
                    assert err < 1e-10
                    max_archive_error = max(max_archive_error, err)
                    recent_saved.append(record)
                    d2_saved.append({**archived.pop((selection["selected_method"], *key)), "method": METHODS[2]})
            results.extend(recent_saved)
            recent_field = None
            by_chainage = {}
            for lag, method in METHODS.items():
                report_day = target_date - timedelta(days=lag)
                daily = reports.get(report_day)
                chainage = float(daily["cumulative_m"]) if daily else None
                trace.append({
                    "split": split, "date": day, "lag_days": lag, "target_events": len(events),
                    "target_report_day": str(report_day), "target_report_source_rows": daily["source_rows"] if daily else "",
                    "target_cumulative_m": chainage, "Dminus2_cumulative_m": d2_chainage,
                    "Dminus2_minus_lag_m": None if chainage is None else d2_chainage - chainage,
                    "absolute_fallback": daily is None,
                })
                if chainage not in by_chainage:
                    if lag == 2 and number != 1:
                        rows = d2_saved
                    else:
                        if recent_field is None:
                            recent_field = kde.dense_mass(recent_kernels, volume)
                        mixture = 0.75 * recent_field + 0.25 * long_field(chainage)
                        assert abs(float(mixture.sum()) - 1) < 1e-10
                        rows = list(clock.score_xyz(mixture, events, method, axes_zyx, volume))
                        dense_days[method] += 1
                        if lag == 2:
                            assert_scores(rows, d2_saved)
                    by_chainage[chainage] = rows
                    kernels = kde.kernel_axes(long_points(chainage), axes_zyx, long)
                    long_at_events = kde.cell_mass_at_events(kernels, indices, volume)
                    nll = -np.log((0.75 * recent_at_events + 0.25 * long_at_events) / volume[tuple(indices.T)])
                    np.testing.assert_allclose([r["density_nll"] for r in rows], nll.repeat(len(clock.BUDGETS)),
                                               atol=1e-10, rtol=0)
                results.extend({**row, "method": method} for row in by_chainage[chainage])
            if number == 1 or number % 15 == 0 or number == len(days):
                print(f"{split}: {number}/{len(days)} event days", flush=True)

    assert not archived and len(results) == sum(n for _, n in kde.EXPECTED.values()) * len(LABELS) * len(clock.BUDGETS)
    assert hashes == {path.relative_to(fusion.ROOT.parent).as_posix(): kde.sha256(path) for path in inputs}
    metrics = kde.summarize(results)
    intervals = common.paired_intervals(results, CONTRASTS)
    pairs = pair_counts(results)
    kde.write_csv(OUT / "event_metrics.csv", results)
    kde.write_csv(OUT / "summary_metrics.csv", metrics)
    kde.write_csv(OUT / "monthly_bootstrap.csv", intervals)
    kde.write_csv(OUT / "hit_overlap.csv", pairs)
    kde.write_csv(OUT / "target_report_trace.csv", trace)
    report(metrics, intervals, pairs, trace)
    kde.write_json(OUT / "completion.json", {
        "status": "completed_and_verified", "score_rows": len(results), "target_event_days": len(trace) // len(LAGS),
        "archived_recent_sparse_max_nll_error": max_archive_error,
        "all_mixture_nll_verified_by_sparse": True, "Dminus2_first_day_dense_scores_match_archive": True,
        "fresh_dense_event_days": dict(dense_days), "source_hashes_unchanged": True,
    })
    print(OUT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run the fixed 6306 replay")
    if not parser.parse_args().run:
        parser.print_help()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="matplotlib_", dir=OUT) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import run_new6_face_relative_kde as common
        import run_new6_long_term_kde_priors as priors

        run(common, priors)


if __name__ == "__main__":
    main()
