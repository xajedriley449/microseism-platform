"""Reanalyse frozen 6306 XYZ event scores by month and reported advance."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_kde_fusion import BUDGETS, LONG, RECENT, T_LAG, WEIGHTS, method_name
from run_dual_clock_kde import PRODUCTION, calendar_regimes, kde, valid_reports


ROOT = Path(__file__).resolve().parent
FUSION = ROOT / "results/kde_fusion_v1"
DUAL = ROOT / "results/dual_clock_kde_v1"
OUT = ROOT / "results/kde_robustness_v2"
FROZEN = method_name(0.25)
EVENT_KEY = ("split", "date", "source_row", "event_id")
REGIMES = {"all": "全部", "zero": "0 m", "low": "(0, 7] m", "active": ">7 m", "unknown": "未知"}
CONTRASTS = ((FROZEN, RECENT), (FROZEN, LONG), (FROZEN, T_LAG), (LONG, RECENT))
METRICS = ("density_nll", "hit", "distance_m")
N_DRAWS = 10000
SEED = 20261121


def indexed(rows, columns):
    result = {}
    for row in rows:
        key = tuple(row[column] for column in columns)
        if key in result:
            raise ValueError(f"Duplicate key {key}")
        result[key] = row
    return result


def audited_archive():
    selection = json.loads((FUSION / "selection.json").read_text(encoding="utf-8"))
    assert selection["selected_method"] == FROZEN and selection["selected_weight_long"] == 0.25
    assert not selection["evaluation_scores_used"]
    axes = kde.domain_axes(kde.DOMAIN)
    target_days = {split: kde.target_events(split, axes[::-1]) for split in kde.EXPECTED}
    canonical = indexed(
        (row for days in target_days.values() for day in days.values() for row in day), EVENT_KEY,
    )
    calendar = calendar_regimes(valid_reports(), target_days)
    archived_calendar = kde.read_csv(DUAL / "regime_calendar.csv")
    assert [{key: str(value) for key, value in row.items()} for row in calendar] == archived_calendar
    scores = indexed(kde.read_csv(FUSION / "event_metrics.csv"), (*EVENT_KEY, "method", "budget"))
    dual_scores = indexed(kde.read_csv(DUAL / "event_metrics.csv"), (*EVENT_KEY, "method", "budget"))
    common = {key: row for key, row in scores.items() if key[-2] in (RECENT, T_LAG)}
    assert common == {key: row for key, row in dual_scores.items() if key[-2] in (RECENT, T_LAG)}

    volume = kde.measures(*axes)["XYZ"]
    max_cell_fraction = float(volume.max() / volume.sum())
    events = defaultdict(dict)
    max_overshoot = 0.0
    for (*identity, method, budget_text), row in scores.items():
        key, budget = tuple(identity), float(budget_text)
        assert row["view"] == "XYZ" and row["energy_band"] == canonical[key]["energy_band"]
        assert budget in BUDGETS
        overshoot = float(row["realized_budget"]) - budget
        assert -1e-10 <= overshoot <= max_cell_fraction + 1e-10
        max_overshoot = max(max_overshoot, overshoot)
        values = (float(row["density_nll"]), int(row["hit"]), float(row["distance_m"]))
        assert np.isfinite(values).all() and values[1] in (0, 1) and values[2] >= 0
        assert not values[1] or values[2] == 0.0
        events[key][method, budget] = values
    assert set(events) == set(canonical)
    max_nll_error = 0.0
    for key, scores_by_method in events.items():
        methods = {FROZEN, RECENT, LONG, T_LAG}
        if key[0] == "validation":
            methods.update(map(method_name, WEIGHTS))
        assert set(scores_by_method) == {(method, budget) for method in methods for budget in BUDGETS}
        for method in methods:
            scores_by_budget = np.asarray([scores_by_method[method, budget] for budget in BUDGETS])
            assert np.ptp(scores_by_budget[:, 0]) < 1e-12
            assert (np.diff(scores_by_budget[:, 1]) >= 0).all()
            assert (np.diff(scores_by_budget[:, 2]) <= 1e-10).all()
        short = scores_by_method[RECENT, BUDGETS[0]][0]
        long = scores_by_method[LONG, BUDGETS[0]][0]
        for weight in (WEIGHTS if key[0] == "validation" else (0.25,)):
            saved = scores_by_method[method_name(weight), BUDGETS[0]][0]
            error = abs(saved - blended_nll(short, long, weight))
            max_nll_error = max(max_nll_error, float(error))
    assert max_nll_error < 1e-10
    return calendar, events, {
        "canonical_events": len(canonical),
        "archive_rows": len(scores),
        "shared_AB_and_T_rows_matching_dual_clock": len(common),
        "max_cell_fraction": max_cell_fraction,
        "max_realized_budget_overshoot": max_overshoot,
        "max_blend_nll_error_vs_saved_events": max_nll_error,
    }


def blended_nll(short, long, weight):
    if weight == 0:
        return short
    if weight == 1:
        return long
    return -np.logaddexp(np.log1p(-weight) - short, np.log(weight) - long)


def block_sums(days, values, blocks):
    positions = {block: i for i, block in enumerate(blocks)}
    indices = [positions[day] for day in days]
    counts = np.bincount(indices, minlength=len(blocks))
    sums = np.stack([np.bincount(indices, weights=column, minlength=len(blocks)) for column in values.T], axis=1)
    return counts, sums


def month_sign_flip(sums):
    """Reference tail probability under exchangeable labels in independent months."""
    nonzero = sums[sums != 0]
    flips = np.arange(1 << len(nonzero))[:, None] >> np.arange(len(nonzero))
    flipped_sums = np.sum((1 - 2 * (flips & 1)) * nonzero, axis=1)
    cutoff = abs(nonzero.sum()) - 1e-12
    return float(np.mean(np.abs(flipped_sums) >= cutoff))


def paired_details(calendar, events):
    summary, monthly, weights = [], [], []
    rng = np.random.default_rng(SEED)
    for split in kde.EXPECTED:
        period = [row for row in calendar if row["split"] == split]
        months = sorted({row["date"][:7] for row in period})
        draws = rng.integers(len(months), size=(N_DRAWS, len(months)))
        for regime in REGIMES:
            selected_days = {row["date"]: row["target_events"] for row in period
                             if regime == "all" or row["regime"] == regime}
            selected = [(key[1], values) for key, values in sorted(events.items())
                        if key[0] == split and key[1] in selected_days]
            event_days = sorted(day for day, count in selected_days.items() if count)
            days = [day for day, _ in selected]
            assert len(days) == sum(selected_days.values()) and sorted(set(days)) == event_days
            n = len(days)
            support = {"split": split, "regime": regime, "calendar_days": len(selected_days),
                       "event_days": len(event_days), "events": n, "event_months": len({day[:7] for day in days})}

            short = np.asarray([row[RECENT, BUDGETS[0]][0] for _, row in selected])
            long = np.asarray([row[LONG, BUDGETS[0]][0] for _, row in selected])
            for weight in WEIGHTS:
                losses = blended_nll(short, long, weight)
                weights.append({**support, "long_weight": weight,
                                "density_nll": float(losses.mean()) if n else "",
                                "difference_vs_recent": float((losses - short).mean()) if n else "",
                                "source": "archived_full_field_scores" if split == "validation" or weight in (0, 0.25, 1)
                                else "derived_at_event_cells"})
            for budget in BUDGETS:
                for method, reference in CONTRASTS:
                    left = np.asarray([row[method, budget] for _, row in selected]).reshape(-1, len(METRICS))
                    right = np.asarray([row[reference, budget] for _, row in selected]).reshape(-1, len(METRICS))
                    paired = left - right
                    day_counts, day_sums = block_sums(days, paired, event_days)
                    counts, sums = block_sums([day[:7] for day in days], paired, months)
                    supported = counts > 0
                    resampled_counts = counts[draws].sum(axis=1)
                    valid_draws = resampled_counts > 0
                    kept = supported & (counts < n)
                    context = {**support, "budget": budget, "method": method, "reference": reference}
                    for j, metric in enumerate(METRICS):
                        difference = paired[:, j]
                        lo = hi = ""
                        if supported.sum() >= 2:
                            means = sums[:, j][draws[valid_draws]].sum(axis=1) / resampled_counts[valid_draws]
                            lo, hi = np.quantile(means, (0.025, 0.975))
                        remaining = (difference.sum() - sums[kept, j]) / (n - counts[kept])
                        hits = metric == "hit" and n > 0
                        summary.append({**context, "metric": metric,
                                        "mean_difference": float(difference.mean()) if n else "",
                                        "monthly_q025": lo, "monthly_q975": hi,
                                        "nonempty_resamples": int(valid_draws.sum()),
                                        "nonzero_difference_months": int(np.count_nonzero(sums[:, j])),
                                        "month_sign_flip_two_sided_p": month_sign_flip(sums[:, j]) if supported.sum() >= 2 else "",
                                        "equal_event_day_difference": float(np.mean(day_sums[:, j] / day_counts)) if n else "",
                                        "equal_event_month_difference": float(np.mean(sums[supported, j] / counts[supported])) if n else "",
                                        "leave_month_out_min": float(remaining.min()) if remaining.size else "",
                                        "leave_month_out_max": float(remaining.max()) if remaining.size else "",
                                        "method_hits": int(left[:, j].sum()) if hits else "",
                                        "reference_hits": int(right[:, j].sum()) if hits else "",
                                        "gained": int((difference == 1).sum()) if hits else "",
                                        "lost": int((difference == -1).sum()) if hits else "",
                                        "both_hit": int(((left[:, j] == 1) & (right[:, j] == 1)).sum()) if hits else ""})
                        for i in np.flatnonzero(supported):
                            monthly.append({"split": split, "regime": regime, "budget": budget,
                                            "method": method, "reference": reference, "metric": metric,
                                            "month": months[i], "events": counts[i],
                                            "mean_difference": sums[i, j] / counts[i],
                                            "difference_leaving_month_out": (difference.sum() - sums[i, j]) / (n - counts[i])
                                            if n > counts[i] else ""})
    return summary, monthly, weights


def write_report(summary, weights):
    idx = indexed(summary, ("split", "regime", "budget", "method", "reference", "metric"))
    grid = indexed(weights, ("split", "regime", "long_weight"))
    nll = "density_nll"

    def fmt(value, scale=1, decimals=4):
        return f"{scale * value:+.{decimals}f}" if value != "" else "—"

    def interval(row, scale=1, decimals=4):
        if row["monthly_q025"] == "":
            return "—"
        return f"[{fmt(row['monthly_q025'], scale, decimals)}, {fmt(row['monthly_q975'], scale, decimals)}]"

    lines = [
        "# 东滩 6306 固定融合的配对稳健性与推进分层",
        "",
        "逐事件复用冻结的 XYZ 概率场评分。以北京时间目标日 00:00 为发行时点，"
        "用连续坐标对齐的 C+D 事件键和 1%、2.5%、5%、10% 真体积预算。"
        "长期权重固定为验证期选定的 0.25。验证期为 2022 年，历史评价期为 2023-01-01 至 2024-01-18。",
        "",
        "## 历史评价期的预算与配对差",
        "",
        "| 真体积预算 | 融合命中 | 近期命中 | 长期命中 | 融合相对近期增/减 | 命中率差及月块 95% 区间（百分点） | 删一事件月后命中率差范围（百分点） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for budget in BUDGETS:
        recent = idx["evaluation", "all", budget, FROZEN, RECENT, "hit"]
        long = idx["evaluation", "all", budget, FROZEN, LONG, "hit"]
        n = recent["events"]
        lines.append(f"| {100 * budget:g}% | {recent['method_hits']}/{n} | {recent['reference_hits']}/{n} "
                     f"| {long['reference_hits']}/{n} | {recent['gained']}/{recent['lost']} "
                     f"| {fmt(recent['mean_difference'], 100, 2)} {interval(recent, 100, 2)} "
                     f"| {fmt(recent['leave_month_out_min'], 100, 2)} 至 {fmt(recent['leave_month_out_max'], 100, 2)} |")
    row = idx["evaluation", "all", BUDGETS[0], FROZEN, RECENT, nll]
    coverage = idx["evaluation", "all", 0.025, FROZEN, RECENT, "hit"]
    anchors = idx["evaluation", "all", 0.025, LONG, RECENT, "hit"]
    fusion_long = idx["evaluation", "all", 0.025, FROZEN, LONG, "hit"]
    lines.extend([
        "",
        f"在 2.5% 预算下，两个端点共同命中 {anchors['both_hit']} 个事件，"
        f"仅近期命中 {anchors['lost']} 个，且仅长期命中 {anchors['gained']} 个。"
        f"融合与长期相比新增 {fusion_long['gained']} 个命中、失去 {fusion_long['lost']} 个。"
        f"融合相对近期的净增益分布在 {coverage['nonzero_difference_months']} 个有差异的月份。"
        f"按各月整块互换方法标签计算的双侧参考概率为 {coverage['month_sign_flip_two_sided_p']:.3f}。",
        "",
        f"融合相对近期的平均 NLL 差为 {fmt(row['mean_difference'])}，月块 95% 区间 {interval(row)}。"
        f"按事件日等权为 {fmt(row['equal_event_day_difference'])}，按有事件月等权为 "
        f"{fmt(row['equal_event_month_difference'])}，逐一删除有事件的月份后为 "
        f"{fmt(row['leave_month_out_min'])} 至 {fmt(row['leave_month_out_max'])}。",
        "",
        "## 按七日净进尺分层",
        "",
        "沿用双时钟的 C[D−2] − C[D−9] 分组。缺有效端点或净进尺为负的日期归入未知。"
        "历史日报的实际到达时间待核实。空间指标的分母为事件，日历日及事件日用于描述各组覆盖。"
        "月块重采样覆盖分期内全部日历月份，保留同月事件配对，以事件计数汇总差值。"
        "零事件的重采样舍去，事件集中于单月时省略区间。"
        "整块标签互换的参考概率以月份独立、各月配对差可互换为假设。",
        "",
        "| 时期 | 七日净进尺 | 日历日 | 事件日 | 事件 | 有事件月 | 融合减近期 NLL 与月块 95% 区间 | 2.5% 近期 → 融合命中 | 增/减 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for split, label in (("validation", "验证"), ("evaluation", "历史评价")):
        for regime, name in REGIMES.items():
            diff = idx[split, regime, 0.025, FROZEN, RECENT, nll]
            hit = idx[split, regime, 0.025, FROZEN, RECENT, "hit"]
            counts = f"{hit['reference_hits']} → {hit['method_hits']} | {hit['gained']}/{hit['lost']}" if diff["events"] else "— | —"
            lines.append(f"| {label} | {name} | {diff['calendar_days']} | {diff['event_days']} | "
                         f"{diff['events']} | {diff['event_months']} | {fmt(diff['mean_difference'])} "
                         f"{interval(diff) if diff['monthly_q025'] != '' else ''} | {counts} |")
    lines.extend([
        "",
        "## 固定权重网格的 NLL 敏感性",
        "",
        "在两个端点都已归一化的条件下，事件体素的密度可按原权重直接混合。"
        "验证期五种权重和历史评价期冻结混合的逐事件 NLL 均与存档逐项校验。"
        "历史评价期另补算 0.50 和 0.75 权重的事件体素密度 NLL。空间预算命中仍采用归档的整场排序结果。",
        "",
        "| 长期场权重 | 验证期 NLL | 历史评价期 NLL | 历史评价期相对近期差值 |",
        "|---:|---:|---:|---:|",
    ])
    for weight in WEIGHTS:
        v, e = (grid[split, "all", weight] for split in kde.EXPECTED)
        lines.append(f"| {weight:.2f} | {v['density_nll']:.6f} | {e['density_nll']:.6f} "
                     f"| {e['difference_vs_recent']:+.6f} |")
    lines.extend([
        "",
        "工况及删月结果属于历史回放的探索性描述。0 m 组可能包含多种生产状态，"
        "验证样本与历史评价样本在月份和推进状态上分布不同。",
        "",
        "在项目目录复现",
        "",
        "```powershell",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_kde_robustness.py",
        "```",
        "",
    ])
    (OUT / "阶段小结.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    sources = (FUSION / "selection.json", FUSION / "event_metrics.csv", DUAL / "event_metrics.csv",
               DUAL / "regime_calendar.csv", kde.CANONICAL, kde.DOMAIN, PRODUCTION,
               ROOT / "run_kde_fusion.py", ROOT / "run_dual_clock_kde.py", Path(kde.__file__),
               kde.ROOT / "src/spatial_metric_repair.py")
    hashes = {path.relative_to(ROOT.parent).as_posix(): kde.sha256(path) for path in sources}
    calendar, events, audit = audited_archive()
    summary, monthly, weights = paired_details(calendar, events)
    assert hashes == {path.relative_to(ROOT.parent).as_posix(): kde.sha256(path) for path in sources}
    OUT.mkdir(parents=True, exist_ok=True)
    kde.write_json(OUT / "protocol.json", {
        "event_key": EVENT_KEY, "view": "XYZ", "true_volume_budget_fractions": BUDGETS,
        "frozen_long_weight": 0.25, "prespecified_weight_grid_from_original_study": WEIGHTS,
        "estimated_weight_on_evaluation": False,
        "advance_regime": "C[D-2]-C[D-9] in m: zero, (0,7], >7 or unknown for missing/negative",
        "availability_verified": False, "forecast_issue": "D 00:00 Asia/Shanghai",
        "contrasts": CONTRASTS, "estimates": "paired means over events, equally weighted event days or event months",
        "bootstrap": {"draws": N_DRAWS, "seed": SEED, "blocks": "all calendar months of each split",
                      "shared_draws_within_split": True, "interval_minimum_supported_months": 2},
        "sign_flip_sensitivity": "two-sided exact enumeration of monthly paired-difference sums under symmetric independent month blocks",
        "source_sha256": hashes,
    })
    for name, rows in (("paired_metrics", summary), ("monthly_contributions", monthly), ("weight_sensitivity", weights)):
        kde.write_csv(OUT / f"{name}.csv", rows)
    write_report(summary, weights)
    kde.write_json(OUT / "completion.json", {"status": "completed_and_verified", **audit, "source_hashes_unchanged": True,
                                            "new_training_runs": 0, "new_full_field_runs": 0})
    print(OUT)


if __name__ == "__main__":
    main()
