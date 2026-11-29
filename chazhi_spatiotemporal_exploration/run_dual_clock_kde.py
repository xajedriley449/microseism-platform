"""Replay fixed-space recent KDE with two predeclared recency clocks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, timedelta
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "chazhi_6306_new6"
sys.path.insert(0, str(SOURCE / "scripts"))
import run_new6_kde_matched_ablation as kde

OUT = HERE / "results/dual_clock_kde_v1"
PRODUCTION = SOURCE / "data/reference/production_daily.csv"
REPLAY = SOURCE / "results/new6_t_lagged_mining_replay_v1/event_metrics.csv"
SELECTION = SOURCE / "results/new6_kde_matched_ablation_v1/selection.json"
AVAILABILITY = SOURCE / "config/mining_fusion.json"
LOOKBACK = 9
LAG = 2
TIME_HALF_LIFE_DAYS = 4.0
ADVANCE_HALF_LIFE_M = 8.0
BUDGETS = (0.01, 0.025, 0.05, 0.10)
KEY = ("split", "date", "source_row", "event_id", "budget")
METRICS = ("density_nll", "hit", "distance_m")
FIXED, TIME, ADVANCE, BOTH, T_LAG = (
    "KDE_AB", "KDE_AB_calendar", "KDE_AB_advance", "KDE_AB_dual", "T_Dminus2_all",
)
CONTRASTS = ((TIME, FIXED), (ADVANCE, FIXED), (BOTH, FIXED), (BOTH, TIME), (BOTH, ADVANCE))
SPLITS = {"validation": ("2022-01-01", "2023-01-01"), "evaluation": ("2023-01-01", "2024-01-19")}
LABELS = {FIXED: "等权 AB KDE", TIME: "日历天衰减", ADVANCE: "累计进尺衰减", BOTH: "双时钟相乘", T_LAG: "前两日报版 T"}


def valid_reports():
    rows = kde.read_csv(PRODUCTION)
    by_day = {date.fromisoformat(r["source_day"]): r for r in rows}
    assert len(by_day) == len(rows)
    return {
        day: row for day, row in by_day.items()
        if row["chainage_valid"] == "1" and np.isfinite(float(row["cumulative_m"]))
    }


def advance_between(later, earlier):
    if later is None or earlier is None:
        return None, "missing_report"
    metres = float(later["cumulative_m"]) - float(earlier["cumulative_m"])
    if metres < -1e-8:
        return None, "negative_net_advance"
    return max(0.0, metres), "valid"


def day_history(target, catalog, reports):
    latest = target - timedelta(days=LAG)
    blocks, timing, progress, trace = [], [], [], []
    for age in range(1, LOOKBACK + 1):
        history_day = target - timedelta(days=age)
        history_report_day = history_day - timedelta(days=LAG)
        assert history_report_day < latest < target
        today_report = reports.get(latest)
        history_report = reports.get(history_report_day)
        metres, status = advance_between(today_report, history_report)
        points = np.asarray(catalog.get((np.datetime64(history_day), "AB"), ()), dtype=float).reshape(-1, 3)
        time_weight = float(np.exp2(-age / TIME_HALF_LIFE_DAYS))
        progress_weight = float(np.exp2(-metres / ADVANCE_HALF_LIFE_M)) if metres is not None else 1.0
        blocks.append(points)
        timing.append(np.full(len(points), time_weight))
        progress.append(np.full(len(points), progress_weight))
        trace.append({
            "date": str(target), "history_day": str(history_day), "history_events": len(points), "lag_natural_days": age,
            "target_report_day": str(latest), "target_source_rows": today_report["source_rows"] if today_report else "",
            "target_cumulative_m": today_report["cumulative_m"] if today_report else "",
            "history_report_day": str(history_report_day),
            "history_source_rows": history_report["source_rows"] if history_report else "",
            "history_cumulative_m": history_report["cumulative_m"] if history_report else "",
            "advance_between_anchors_m": "" if metres is None else metres, "advance_status": status,
            "calendar_weight": time_weight, "advance_weight": progress_weight,
        })
    time, advance = np.concatenate(timing), np.concatenate(progress)
    return np.concatenate(blocks), {TIME: time, ADVANCE: advance, BOTH: time * advance}, trace


def calendar_regimes(reports, targets_by_split):
    rows = []
    for split, (start, end) in SPLITS.items():
        for value in np.arange(start, end, dtype="datetime64[D]"):
            day = date.fromisoformat(str(value))
            latest, earliest = (day - timedelta(days=lag) for lag in (LAG, LAG + 7))
            metres, status = advance_between(reports.get(latest), reports.get(earliest))
            if metres is None:
                group = "unknown"
            elif metres == 0:
                group = "zero"
            elif metres <= 7:
                group = "low"
            else:
                group = "active"
            rows.append({
                "split": split, "date": str(day), "regime": group, "start_report_day": str(earliest),
                "end_report_day": str(latest), "net_advance_m": "" if metres is None else metres, "status": status,
                "target_events": len(targets_by_split[split].get(str(day), ())),
            })
    return rows


def weighted_kernel_axes(masses, weights):
    assert len(masses[0]) == len(weights) and np.all(np.isfinite(weights)) and np.all(weights > 0)
    z, y, x = masses
    return z * weights[:, None], y, x


def check_weighted_normalization():
    # Known two-source mixture with unequal mass captured inside the domain.
    axes = (np.array([[0.2, 0.7], [0.5, 0.4]]), np.array([[0.4, 0.5], [0.3, 0.5]]),
            np.array([[0.8, 0.1], [0.3, 0.2]]))
    volume = np.ones((2, 2, 2), dtype=float)
    volume[0, :, :] *= 0.4
    weights = np.array([1.0, 3.0])
    raw = sum(w * np.einsum("i,j,k->ijk", *factors) for w, factors in zip(weights, zip(*axes, strict=True), strict=True))
    expected = (1.0 - kde.BACKGROUND) * raw / raw.sum() + kde.BACKGROUND * volume / volume.sum()
    got = kde.dense_mass(weighted_kernel_axes(axes, weights), volume)
    assert np.allclose(got, expected, rtol=0, atol=1e-15) and abs(got.sum() - 1.0) < 1e-15
    assert np.array_equal(kde.dense_mass(weighted_kernel_axes(axes, np.ones(2)), volume), kde.dense_mass(axes, volume))


def score_xyz(field, events, method, axes_zyx, volume):
    # Same density ranking, stable flat-index tie break and physical-volume prefix as the frozen scores.
    density = (field / volume).ravel()
    order = np.argsort(-density, kind="stable")
    cumulative = np.cumsum(volume.ravel()[order])
    total = volume.sum()
    cutoffs = np.searchsorted(cumulative, np.asarray(BUDGETS) * total, side="left")
    selected = order[: cutoffs[-1] + 1]
    indices = np.unravel_index(selected, volume.shape)
    lower = [edge[index] for edge, index in zip(axes_zyx, indices, strict=True)]
    upper = [edge[index + 1] for edge, index in zip(axes_zyx, indices, strict=True)]
    for event in events:
        cell = np.ravel_multi_index(kde.event_index(event, "XYZ"), volume.shape)
        hit_rank = np.flatnonzero(selected == cell)
        hits = hit_rank[0] <= cutoffs if hit_rank.size else np.zeros(len(BUDGETS), dtype=bool)
        distances_squared = np.zeros(len(selected))
        for point, lo, hi in zip(kde.event_point(event, "XYZ"), lower, upper, strict=True):
            distances_squared += np.maximum(np.maximum(lo - point, point - hi), 0.0) ** 2
        distances = np.sqrt(np.minimum.accumulate(distances_squared)[cutoffs])
        assert np.all(distances[hits] == 0.0)
        nll = -float(np.log(max(density[cell], 1e-300)))
        for budget, cutoff, hit, distance in zip(BUDGETS, cutoffs, hits, distances, strict=True):
            yield {
                "split": event["split"], "date": event["date"], "source_row": event["source_row"],
                "event_id": event["event_id"], "energy_band": int(event["energy_band"]), "method": method,
                "view": "XYZ", "budget": budget, "realized_budget": float(cumulative[cutoff] / total),
                "density_nll": nll, "hit": int(hit), "distance_m": float(distance),
            }


def saved_scores():
    rows = {}
    for row in kde.read_csv(REPLAY):
        if row["view"] != "XYZ" or row["method"] not in (FIXED, T_LAG) or float(row["budget"]) not in BUDGETS:
            continue
        for col in ("budget", "realized_budget", "density_nll", "distance_m"):
            row[col] = float(row[col])
        for col in ("energy_band", "hit"):
            row[col] = int(row[col])
        key = (row["method"], *(row[col] for col in KEY))
        assert key not in rows
        rows[key] = row
    return rows


def paired_intervals(rows):
    paired = defaultdict(dict)
    for row in rows:
        key = tuple(row[col] for col in KEY)
        assert row["method"] not in paired[key]
        paired[key][row["method"]] = row
    diffs = defaultdict(list)
    for (split, day, _source_row, _event_id, budget), methods in paired.items():
        assert set(methods) == set(LABELS)
        for left, right in CONTRASTS:
            diffs[split, budget, left, right].append((day[:7], [methods[left][m] - methods[right][m] for m in METRICS]))
    rng = np.random.default_rng(kde.BOOTSTRAP_SEED)
    results = []
    for split, (start, end) in SPLITS.items():
        ends_month = str(np.datetime64(end, "D") - np.timedelta64(1, "D"))[:7]
        months = np.arange(np.datetime64(start[:7]), np.datetime64(ends_month) + np.timedelta64(1, "M"))
        month_index = {str(month): i for i, month in enumerate(months)}
        draws = rng.integers(len(months), size=(kde.RESAMPLES, len(months)))
        for (group_split, budget, left, right), group in sorted(diffs.items()):
            if group_split != split:
                continue
            month_of_event, values = zip(*group, strict=True)
            labels = [month_index[month] for month in month_of_event]
            counts = np.bincount(labels, minlength=len(months))[draws].sum(axis=1)
            valid = counts > 0
            for metric, differences in zip(METRICS, np.asarray(values).T, strict=True):
                sums = np.bincount(labels, weights=differences, minlength=len(months))
                means = sums[draws[valid]].sum(axis=1) / counts[valid]
                lo, hi = np.quantile(means, (0.025, 0.975))
                results.append({
                    "split": split, "budget": budget, "method": left, "reference": right, "metric": metric,
                    "events": len(group), "mean_difference": float(differences.mean()), "q025": float(lo),
                    "q975": float(hi), "valid_draws": int(valid.sum()), "supported_months": len(set(labels)),
                })
    return results


def summarize_regimes(scores, calendar):
    by_period = defaultdict(list)
    grouped_scores = defaultdict(list)
    groups = {(row["split"], row["date"]): row["regime"] for row in calendar}
    for row in calendar:
        by_period[row["split"], row["regime"]].append(row)
    for row in scores:
        grouped_scores[row["split"], groups[row["split"], row["date"]], row["method"], row["budget"]].append(row)
    result = []
    for (split, regime), days in sorted(by_period.items()):
        n = sum(row["target_events"] for row in days)
        for method in LABELS:
            for budget in BUDGETS:
                rows = grouped_scores[split, regime, method, budget]
                assert len(rows) == n
                result.append({
                    "split": split, "regime": regime, "method": method, "budget": budget,
                    "calendar_days": len(days), "target_event_days": sum(row["target_events"] > 0 for row in days),
                    "target_events": n, "hits": sum(row["hit"] for row in rows),
                    "density_nll": float(np.mean([row["density_nll"] for row in rows])) if rows else "",
                    "mean_distance_m": float(np.mean([row["distance_m"] for row in rows])) if rows else "",
                })
    return result


def write_report(summary, intervals, regimes, support):
    cd = {(r["split"], r["method"], r["budget"]): r for r in summary if r["subset"] == "CD"}
    lines = [
        "# 6306 固定坐标 AB KDE 的双时钟对照", "",
        "所有 KDE 都在矿区固定 XYZ 上使用目标日前九个自然日的相同 A+B 事件。"
        "空间带宽固定为水平 40 m、垂向 80 m。日历权重每 4 个自然日减半，进尺权重每推进 8 m 减半，组合权重为二者相乘。"
        "相乘会叠加两种衰减，且两钟相关时可能进一步缩短有效记忆。"
        "尺度由九日窗口及生产日常见推进量预设，无模型选优或重新调参。日历钟按事件所在自然日计算，时间粒度为日。", "",
        "进尺差取目标日和历史事件日各自前两日的有效日报累计里程。日报历史到达时间未知，D−2 是回放假设。"
        "缺任一锚点或累计差为负时，该点进尺权重取 1 并记录。核中心、体素积分、全域归一及万分之一均匀物理体积背景共用。"
        "前两日报版 T 为原冻结模型的历史回放。6306 评价日期已经用于此前探索。", "",
    ]
    for split, title in (("validation", "验证期"), ("evaluation", "历史评价期")):
        lines.extend([f"## {title}", "", "| 方法 | XYZ 密度 NLL ↓ | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 | 5% 全事件均距 |", "|---|---:|---:|---:|---:|---:|---:|"])
        for method, label in LABELS.items():
            rows = [cd[split, method, budget] for budget in BUDGETS]
            hits = " | ".join(f"{r['hits']}/{r['events']}" for r in rows)
            lines.append(f"| {label} | {rows[0]['density_nll']:.4f} | {hits} | {rows[2]['mean_distance_m']:.2f} m |")
        lines.append("")
        for r in intervals:
            if r["split"] == split and r["budget"] == 0.05 and r["metric"] == "density_nll" and r["reference"] == FIXED:
                lines.append(f"- {LABELS[r['method']]}相对等权的 NLL 差为 {r['mean_difference']:+.4f}，月块 95% 区间 [{r['q025']:+.4f}, {r['q975']:+.4f}]。")
        lines.append("")
    best = {
        split: min((FIXED, TIME, ADVANCE, BOTH), key=lambda method: cd[split, method, 0.05]["density_nll"])
        for split in SPLITS
    }
    lines.extend([
        "按 XYZ 密度 NLL，四组 KDE 的最低点估计分别出现在验证期的"
        f"{LABELS[best['validation']]}和评价期的{LABELS[best['evaluation']]}。"
        "这些点估计用于描述固定配对结果，未据此选定衰减模型。", "",
    ])
    lines.extend([
        "## 已报告的推进状态", "",
        "按 D−9 到 D−2 有效累进尺之差，分为 0 m、(0, 7] m 和 >7 m。"
        "0 m 指七日净进尺为零，可能含检修或工作面状态变化。以下为分组描述，事件日之外仅用于交代日历分母。", "",
        "| 时期 | 七日净进尺 | 日历日 | 事件日 | C+D 事件 | 等权 NLL | 日历 NLL | 进尺 NLL | 双钟 NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    idx = {(r["split"], r["regime"], r["method"]): r for r in regimes if r["budget"] == 0.05}
    for split, period in (("validation", "验证"), ("evaluation", "评价")):
        for regime, label in (("zero", "0 m"), ("low", "(0, 7] m"), ("active", ">7 m"), ("unknown", "未知")):
            first = idx.get((split, regime, FIXED))
            if first is None:
                continue
            vals = [idx[split, regime, m]["density_nll"] for m in (FIXED, TIME, ADVANCE, BOTH)]
            scores = " | ".join(f"{x:.4f}" if x != "" else "—" for x in vals)
            lines.append(f"| {period} | {label} | {first['calendar_days']} | {first['target_event_days']} | {first['target_events']} | {scores} |")
    fallback = sum(row["advance_fallback_events"] for row in support)
    lines.extend(["", f"累计进尺权重回退覆盖 {fallback} 个历史事件窗口记录。逐事件评分、月块配对、状态分组和日报追踪已保存。"])
    (OUT / "阶段小结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run the read-only data replay and write fresh ledgers")
    if not parser.parse_args().run:
        parser.print_help()
        return
    check_weighted_normalization()
    OUT.mkdir(parents=True, exist_ok=True)
    protected = (kde.DOMAIN, kde.EVENTS, kde.CANONICAL, PRODUCTION, REPLAY, SELECTION, AVAILABILITY, Path(kde.__file__))
    hashes = {str(p.relative_to(SOURCE)): kde.sha256(p) for p in protected}
    selected = json.loads(SELECTION.read_text(encoding="utf-8"))
    assert selected["selection_split"] == "validation" and selected["evaluation_scores_used_for_selection"] is False
    candidate = kde.Candidate(**selected["selected_global"])
    assert candidate == kde.Candidate("AB", 40, 80)
    kde.write_json(OUT / "protocol.json", {
        "forecast_issue": "D 00:00 Asia/Shanghai", "history": "D−9…D−1 raw in-domain A+B, fixed XYZ",
        "source_bandwidth": selected["selected_global"], "background_probability": kde.BACKGROUND,
        "calendar_weight": "2**(-natural_day_age/4)", "advance_weight": "2**(-(C[D−2]-C[s−2])/8)",
        "both_weight": "calendar_weight*advance_weight", "advance_unit": "metres", "report_lag_days": LAG,
        "availability_verified": False, "missing_or_negative_advance_weight": 1,
        "advance_regime": "C[D−2]-C[D−9]: 0, (0,7], >7 m; missing endpoint or negative net unknown",
        "candidate_selection": "fixed by design before scoring; no tuning on either split",
        "existing_T_reference": T_LAG, "budget_fractions": BUDGETS,
        "monthly_blocks": "calendar months including zero-event months, paired 2000 draws",
        "source_sha256": hashes, "existing_periods_have_been_examined": True,
        "training_runs": 0, "neural_forward_passes": 0,
    })
    axes = kde.domain_axes(kde.DOMAIN)
    axes_zyx = axes[::-1]
    volume = kde.measures(*axes)["XYZ"]
    catalog = kde.catalog_by_date(axes_zyx)
    targets = {split: kde.target_events(split, axes_zyx) for split in SPLITS}
    reports = valid_reports()
    calendar = calendar_regimes(reports, targets)
    saved = saved_scores()
    scores, trace, support = [], [], []
    sparse_reference_max_error = 0.0
    dense_reference_checks = 0
    for split, days in targets.items():
        for index, (day, events) in enumerate(sorted(days.items()), start=1):
            points, weights, sources = day_history(date.fromisoformat(day), catalog, reports)
            assert np.array_equal(points, kde.history(day, candidate.source, catalog))
            trace.extend({"split": split, **row} for row in sources)
            record = {"split": split, "date": day, "target_events": len(events), "history_events": len(points),
                      "advance_fallback_events": sum(row["history_events"] for row in sources if row["advance_status"] != "valid")}
            for method, w in weights.items():
                record[f"ess_{method}"] = float(w.sum() ** 2 / np.square(w).sum()) if len(w) else 0.0
            support.append(record)
            masses = kde.kernel_axes(points, axes_zyx, candidate)
            idx = np.asarray([kde.event_index(event, "XYZ") for event in events])
            cell = tuple(idx.T)
            uniform = weighted_kernel_axes(masses, np.ones(len(points)))
            uniform_nll = -np.log(kde.cell_mass_at_events(uniform, idx, volume) / volume[cell])
            for event, nll in zip(events, uniform_nll, strict=True):
                for budget in BUDGETS:
                    key = (split, day, event["source_row"], event["event_id"], budget)
                    fixed, t = (saved.pop((method, *key)) for method in (FIXED, T_LAG))
                    sparse_reference_max_error = max(sparse_reference_max_error, abs(float(nll) - fixed["density_nll"]))
                    scores.extend((fixed, t))
            if index == 1:
                calculator = tuple(score_xyz(kde.dense_mass(uniform, volume), events, FIXED, axes_zyx, volume))
                lookup = {tuple(r[col] for col in KEY): r for r in scores if r["method"] == FIXED}
                for row in calculator:
                    reference = lookup[tuple(row[col] for col in KEY)]
                    assert all(abs(reference[m] - row[m]) < 1e-9 for m in METRICS)
                    dense_reference_checks += 1
            for method, w in weights.items():
                weighted = weighted_kernel_axes(masses, w)
                field = kde.dense_mass(weighted, volume)
                assert np.all(np.isfinite(field)) and field.min() >= 0 and abs(float(field.sum()) - 1.0) < 1e-10
                assert np.allclose(field[cell], kde.cell_mass_at_events(weighted, idx, volume), rtol=0, atol=1e-12)
                scores.extend(score_xyz(field, events, method, axes_zyx, volume))
            if index == 1 or index % 15 == 0 or index == len(days):
                print(f"{split}: {index}/{len(days)} event days", flush=True)
    assert not saved and sparse_reference_max_error < 1e-9
    assert hashes == {str(p.relative_to(SOURCE)): kde.sha256(p) for p in protected}
    summary = kde.summarize(scores)
    intervals = paired_intervals(scores)
    regimes = summarize_regimes(scores, calendar)
    for name, values in (("event_metrics", scores), ("summary_metrics", summary), ("monthly_bootstrap", intervals),
                         ("regime_metrics", regimes), ("regime_calendar", calendar), ("history_inputs", trace), ("history_support", support)):
        kde.write_csv(OUT / f"{name}.csv", values)
    write_report(summary, intervals, regimes, support)
    kde.write_json(OUT / "completion.json", {
        "status": "completed_and_verified", "paired_event_rows": len(scores), "weighted_toy_integrals_verified": True,
        "uniform_sparse_nll_max_error": sparse_reference_max_error, "uniform_dense_reference_event_budget_checks": dense_reference_checks,
        "source_files_unchanged": True, "all_weighted_fields_normalized": True,
        "target_event_days": len(support), "target_events": sum(r["target_events"] for r in support),
        "advance_weight_fallback_across_windows": sum(r["advance_fallback_events"] for r in support),
        "training_runs": 0, "neural_forward_passes": 0,
    })
    print(OUT)


if __name__ == "__main__":
    main()
