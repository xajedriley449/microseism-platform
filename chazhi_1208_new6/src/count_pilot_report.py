"""Score the frozen 1208 count-head comparisons on matched calendar days."""

from collections import defaultdict
import csv
from datetime import date
import json
import math
from pathlib import Path

import numpy as np


REFERENCES = ("constant", "history9")
ARMS = ("H0", "H", "HM")
METHODS = (*REFERENCES, *ARMS)
METRICS = ("poisson_nll", "mae", "rmse", "brier", "bias")
JOINT_METRICS = (
    "count_poisson_nll", "spatial_mass_nll", "factorial_correction", "joint_voxel_poisson_nll",
)
PAIRS = (("H", "H0"), ("HM", "H"), *((method, "history9") for method in METHODS if method != "history9"))
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261116


def _daily_groups(daily):
    groups = defaultdict(dict)
    targets = defaultdict(dict)
    day_splits = {}
    for row in daily:
        split, method = row["split"], row["method"]
        day = date.fromisoformat(row["date"]).isoformat()
        seed = "baseline" if method in REFERENCES else int(row["seed"])
        n, mu, nll = int(row["n_cd"]), float(row["mu"]), float(row["poisson_nll"])
        if method not in METHODS or n < 0 or n != float(row["n_cd"]) or mu < 0 or (mu == 0 and n):
            raise ValueError(f"Invalid count prediction on {day} for {method}")
        if method in REFERENCES and row["seed"] != "baseline":
            raise ValueError(f"Reference {method} must occur once per day")
        expected = mu - (n * math.log(mu) if n else 0.0) + math.lgamma(n + 1)
        if not math.isclose(nll, expected, rel_tol=2e-6, abs_tol=2e-6):
            raise ValueError(f"Poisson likelihood does not match the daily prediction for {method} on {day}")
        if day_splits.setdefault(day, split) != split or targets[split].setdefault(day, n) != n:
            raise ValueError(f"Inconsistent split or target count on {day}")
        values = groups[split, method, seed]
        if day in values:
            raise ValueError(f"Duplicate daily result {split}/{method}/{seed}/{day}")
        error = mu - n
        values[day] = (nll, abs(error), error**2, (-math.expm1(-mu) - (n > 0))**2, error)

    if not {"validation", "evaluation"}.issubset(targets):
        raise ValueError("Count reporting requires validation and evaluation results")
    seeds = sorted({seed for _, _, seed in groups if seed != "baseline"})
    if not seeds:
        raise ValueError("Count reporting requires learned seeds")
    for split, truth in targets.items():
        for method in METHODS:
            for seed in (["baseline"] if method in REFERENCES else seeds):
                if groups.get((split, method, seed), {}).keys() != truth.keys():
                    raise ValueError(f"Incomplete dates for {split}/{method}/{seed}")
    return groups, targets, seeds


def _matrix(groups, split, method, seeds, days):
    return np.array([[groups[split, method, seed][day] for day in days]
                     for seed in (["baseline"] if method in REFERENCES else seeds)], dtype=np.float64)


def _metrics(values):
    result = values.mean(axis=1)
    result[..., 2] = np.sqrt(result[..., 2])
    return result


def _metric_values(values):
    return {name: float(value) for name, value in zip(METRICS, values)}


def _summarize_count(groups, targets, seeds):
    by_seed, pooled, zero_active = [], [], []
    matrices = {}
    for split, truth in targets.items():
        days = sorted(truth)
        active = np.array([truth[day] > 0 for day in days])
        for method in METHODS:
            method_seeds = ["baseline"] if method in REFERENCES else seeds
            values = _matrix(groups, split, method, seeds, days)
            matrices[split, method] = values
            metrics = _metrics(values)
            common = {"split": split, "method": method, "days": len(days), "events": sum(truth.values())}
            by_seed.extend({**common, "seed": seed, **_metric_values(row)}
                           for seed, row in zip(method_seeds, metrics))
            pooled.append({**common, "replicates": len(method_seeds), **_metric_values(metrics.mean(axis=0))})
            for day_type, mask in (("zero", ~active), ("active", active)):
                nll_sum = float(values[:, mask, 0].sum(axis=1).mean())
                n_days = int(mask.sum())
                zero_active.append({
                    **common, "day_type": day_type, "subset_days": n_days, "nll_sum": nll_sum,
                    "nll_per_subset_day": nll_sum / n_days if n_days else None,
                    "nll_contribution_per_split_day": nll_sum / len(days),
                })
    return by_seed, pooled, zero_active, matrices


def _select(pooled):
    validation = {row["method"]: row["poisson_nll"] for row in pooled if row["split"] == "validation"}
    best = min(ARMS, key=validation.__getitem__)
    gain = validation["history9"] - validation[best]
    return {
        "selection_split": "validation", "selection_metric": "mean_daily_full_poisson_nll",
        "promotion_reference": "history9", "best_trained": best, "promoted": gain > 0,
        "selected": best if gain > 0 else "history9", "validation_gain_vs_history9": gain,
        "validation_poisson_nll": validation,
    }


def select_count_method(daily):
    """Choose via the validation split and fall back to history9 on a tie or loss."""
    groups, targets, seeds = _daily_groups(daily)
    _, pooled, _, _ = _summarize_count(groups, {"validation": targets["validation"]}, seeds)
    return _select(pooled)


def _draws(days):
    months = sorted({day[:7] for day in days})
    indices = [np.flatnonzero([day.startswith(month) for day in days]) for month in months]
    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(len(months), size=(BOOTSTRAP_REPS, len(months)))
    sampled_days = np.array([len(month) for month in indices])[sampled].sum(axis=1)
    return months, indices, sampled, sampled_days


def _bootstrap(values, month_indices, sampled, sampled_days):
    totals = np.stack([values[:, indices, :].sum(axis=1) for indices in month_indices], axis=1)
    metrics = totals[:, sampled, :].sum(axis=2) / sampled_days[None, :, None]
    metrics[..., 2] = np.sqrt(metrics[..., 2])
    return metrics.mean(axis=0)


def _paired_comparisons(targets, matrices):
    paired, bootstrap = [], []
    for split, truth in targets.items():
        days = sorted(truth)
        active = np.array([truth[day] > 0 for day in days])
        for method, reference in PAIRS:
            candidate, comparison = matrices[split, method], matrices[split, reference]
            delta = _metrics(candidate).mean(axis=0) - _metrics(comparison).mean(axis=0)
            daily_delta = (candidate[..., 0] - comparison[..., 0]).mean(axis=0)
            common = {"split": split, "method": method, "reference": reference, "days": len(days),
                      "replicates": max(len(candidate), len(comparison))}
            paired.append({
                **common, **{f"{name}_delta": value for name, value in _metric_values(delta).items()},
                "zero_nll_delta_per_split_day": float(daily_delta[~active].sum() / len(days)),
                "active_nll_delta_per_split_day": float(daily_delta[active].sum() / len(days)),
            })
            if split == "evaluation":
                months, month_indices, sampled, sampled_days = _draws(days)
                draws = (_bootstrap(candidate, month_indices, sampled, sampled_days)
                         - _bootstrap(comparison, month_indices, sampled, sampled_days))
                lower, upper = np.quantile(draws, (0.025, 0.975), axis=0)
                for metric, estimate, lo, hi in zip(METRICS, delta, lower, upper):
                    bootstrap.append({**common, "metric": metric, "delta": float(estimate),
                                      "lower_95": float(lo) if len(months) > 1 else None,
                                      "upper_95": float(hi) if len(months) > 1 else None,
                                      "months": len(months), "month_labels": ",".join(months),
                                      "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED})
    return paired, bootstrap


def _summarize_joint(joint, groups, targets, seeds):
    joint_groups = defaultdict(dict)
    for row in joint:
        split, day, method = row["split"], row["date"], row["method"]
        spatial_seed = int(row["spatial_seed"])
        count_seed = "baseline" if method in REFERENCES else int(row["seed"])
        if spatial_seed not in seeds or (method in ARMS and count_seed != spatial_seed):
            raise ValueError(f"Unexpected seed pairing for {method} on {day}")
        daily_nll = groups[split, method, count_seed][day][0]
        values = tuple(float(row[name]) for name in JOINT_METRICS)
        if (not all(math.isfinite(value) for value in values)
                or not math.isclose(values[0], daily_nll, rel_tol=2e-6, abs_tol=2e-6)
                or not math.isclose(sum(values[:3]), values[3], rel_tol=2e-6, abs_tol=2e-6)):
            raise ValueError(f"Inconsistent joint likelihood components on {day}")
        series = joint_groups[split, method, count_seed, spatial_seed]
        if day in series:
            raise ValueError(f"Duplicate joint forecast for {method}/{spatial_seed} on {day}")
        series[day] = values

    by_seed, pooled = [], []
    for split, truth in targets.items():
        for method in METHODS:
            present = []
            for spatial_seed in seeds:
                count_seed = "baseline" if method in REFERENCES else spatial_seed
                series = joint_groups.get((split, method, count_seed, spatial_seed))
                if series is None:
                    continue
                if series.keys() != truth.keys():
                    raise ValueError(f"Incomplete joint forecasts for {split}/{method}/{spatial_seed}")
                metrics = np.mean(list(series.values()), axis=0)
                present.append(metrics)
                by_seed.append({"split": split, "method": method, "count_seed": count_seed,
                                "spatial_seed": spatial_seed, "days": len(truth),
                                **dict(zip(JOINT_METRICS, map(float, metrics)))})
            if present:
                if len(present) != len(seeds):
                    raise ValueError(f"Incomplete joint seed pairing for {split}/{method}")
                pooled.append({"split": split, "method": method, "spatial_replicates": len(present),
                               "days": len(truth),
                               **dict(zip(JOINT_METRICS, map(float, np.mean(present, axis=0))))})
    return by_seed, pooled


def _write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _write_text(path, contents):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(contents, encoding="utf-8")
    tmp.replace(path)


def _report(selection, targets, pooled, paired, bootstrap, joint, runs, outputs):
    validation = targets["validation"]
    evaluation = targets["evaluation"]
    selected = selection["selected"]
    selected_nll = selection["validation_poisson_nll"][selected]
    history_nll = selection["validation_poisson_nll"]["history9"]
    decision = "采用" if selection["promoted"] else "保留"
    lines = [
        "# 石拉乌素 1208 次数模型配对结果",
        "",
        (f"验证期为 {min(validation)} 至 {max(validation)}，共 {len(validation)} 天。"
         f"按日均完整 Poisson NLL {decision} **{selected}**（{selected_nll:.6f}），"
         f"`history9` 为 {history_nll:.6f}。"),
        (f"留后期为 {min(evaluation)} 至 {max(evaluation)}，共 {len(evaluation)} 天、"
         f"{sum(evaluation.values())} 个 C+D 事件。"),
        "",
        "## 留后期次数预测",
        "",
        "| 模型 | Poisson NLL | MAE | RMSE | Brier | 偏差（预测减实际） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in pooled:
        if row["split"] == "evaluation":
            cells = " | ".join(f"{row[key]:.6f}" for key in METRICS)
            lines.append(f"| {row['method']} | {cells} |")
    lines.extend(("", "确定性基线每个日期统计一次，训练模型先按种子计算指标，再取算术平均。"
                  "Brier 采用发生至少一次 C+D 事件的 Poisson 概率。", "", "## 留后期配对差",
                  "", "| 配对（前者减后者） | ΔNLL | 95% 月块区间 | 零事件日贡献 | 活跃日贡献 |",
                  "| --- | ---: | ---: | ---: | ---: |"))
    intervals = {(row["method"], row["reference"]): row for row in bootstrap if row["metric"] == "poisson_nll"}
    for row in paired:
        if row["split"] != "evaluation":
            continue
        method, reference = row["method"], row["reference"]
        interval = intervals[method, reference]
        lo, hi = interval["lower_95"], interval["upper_95"]
        bounds = f"[{lo:.6f}, {hi:.6f}]" if lo is not None else "—"
        lines.append(f"| {method} − {reference} | {row['poisson_nll_delta']:.6f} | {bounds} | "
                     f"{row['zero_nll_delta_per_split_day']:.6f} | {row['active_nll_delta_per_split_day']:.6f} |")
    n_months = next(iter(intervals.values()))["months"]
    lines.extend(("", (f"区间由留后期 {n_months} 个日历月整块配对重抽 {BOOTSTRAP_REPS:,} 次得到。"
                        "两类日期的 NLL 贡献均除以留后期总天数，相加得到 ΔNLL。")))
    if joint:
        lines.extend(("", "## 固定空间场的联合似然", "",
                      "所有次数模型使用同日期、同空间种子的概率场。"
                      "联合 Poisson NLL 包含次数 NLL、空间分配 NLL 和体素计数阶乘校正。",
                      "", "| 模型 | 留后期日均联合 Poisson NLL |", "| --- | ---: |"))
        for row in joint:
            if row["split"] == "evaluation":
                lines.append(f"| {row['method']} | {row['joint_voxel_poisson_nll']:.6f} |")
    lines.extend(("", "## 核查文件", ""))
    if runs:
        lines.extend((f"训练记录共 {len(runs)} 条。 [训练记录](training/runs.csv)", ""))
    lines.extend(f"- [{name}]({path.name})" for name, path in outputs.items() if name != "阶段小结")
    return "\n".join(lines) + "\n"


def publish_count_report(folder: Path, daily: list[dict], joint: list[dict], runs: list[dict]) -> dict:
    """Publish matched validation and held-out summaries alongside the raw predictions."""
    groups, targets, seeds = _daily_groups(daily)
    by_seed, pooled, zero_active, matrices = _summarize_count(groups, targets, seeds)
    selection = _select(pooled)
    paired, bootstrap = _paired_comparisons(targets, matrices)
    joint_by_seed, joint_pooled = _summarize_joint(joint, groups, targets, seeds)

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tables = (
        ("次数指标（按种子）", "count_metrics_by_seed.csv", by_seed),
        ("次数指标汇总", "count_metrics.csv", pooled),
        ("零事件日和活跃日的贡献", "zero_active_decomposition.csv", zero_active),
        ("配对差", "count_paired_deltas.csv", paired),
        ("月块区间", "monthly_bootstrap.csv", bootstrap),
        ("联合指标（按种子）", "joint_metrics_by_seed.csv", joint_by_seed),
        ("联合指标汇总", "joint_metrics.csv", joint_pooled),
    )
    outputs = {}
    for label, filename, rows in tables:
        if rows:
            path = folder / filename
            _write_csv(path, rows)
            outputs[label] = path
    outputs["验证期选型"] = folder / "selection_count.json"
    _write_text(outputs["验证期选型"], json.dumps(selection, indent=2, ensure_ascii=False) + "\n")
    outputs["阶段小结"] = folder / "阶段小结.md"
    _write_text(outputs["阶段小结"], _report(selection, targets, pooled, paired, bootstrap, joint_pooled, runs, outputs))
    return {**selection, "count_metrics": pooled, "paired_deltas": paired,
            "joint_metrics": joint_pooled, "outputs": outputs}
