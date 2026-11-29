"""Tabulate validation and held-out spatial comparisons on identical event keys."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from spatial_pilot_metrics import paired_deltas, summarize_metrics


MEASURES = ("density_nll", "hit_5", "distance_5_m", "hit_10", "distance_10_m")
PAIRS = (("XY", "History_AB"), ("XY", "History_CD"),
         ("XY_XZ", "XY"), ("XYZ", "XY_XZ"), ("XYZ_M", "XYZ"), ("XYZ_MS", "XYZ_M"))
LABELS = {
    "History_AB": "原始 AB 历史热点",
    "History_CD": "原始 C+D 历史热点",
    "XY": "单视图 XY",
    "XY_XZ": "双视图 XY+XZ",
    "XYZ": "三视图",
    "XYZ_M": "三视图 + 历史进尺",
    "XYZ_MS": "三视图 + 历史进尺 + K47",
}


def value(row, name):
    cell = row[name]
    if cell in ("True", "False"):
        return float(cell == "True")
    return float(cell)


def write_csv(path, rows):
    pending = path.with_suffix(".csv.tmp")
    with pending.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def pooled(seed_rows):
    groups = defaultdict(list)
    for row in seed_rows:
        groups[(row["split"], row["view"], row["arm"])].append(row)
    return [
        {
            "split": split, "view": view, "arm": arm, "seeds": len(group),
            "events_per_seed": group[0]["events"],
            **{name: float(np.mean([row[name] for row in group])) for name in MEASURES},
        }
        for (split, view, arm), group in groups.items()
    ]


def paired(all_rows):
    seeds = sorted({row["seed"] for row in all_rows if row["seed"] != "baseline"})
    paired_rows = []
    for method, reference in PAIRS:
        subset = [row for row in all_rows if row["arm"] in (method, reference) and row["seed"] != "baseline"]
        if reference.startswith("History_"):
            subset.extend({**row, "seed": seed} for row in all_rows if row["arm"] == reference for seed in seeds)
        for row in paired_deltas(subset, method, reference, pair_keys=("date", "event_id", "seed"),
                                 bootstrap_reps=2000, bootstrap_seed=20260301):
            if row["months"] == 1:
                for name in MEASURES:
                    row[f"delta_{name}_ci95_low"] = ""
                    row[f"delta_{name}_ci95_high"] = ""
            paired_rows.append(row)
    return paired_rows


def publish_report(folder: Path, rows, reports, sizes):
    rows = [{**row, "seed": str(row["seed"]), **{name: value(row, name) for name in MEASURES}} for row in rows]
    seed_rows = summarize_metrics(rows)
    if any(row["events"] != sizes[row["split"]]["cd_events"] for row in seed_rows):
        raise ValueError("Inconsistent validation or evaluation event denominator")
    combined = pooled(seed_rows)
    differences = paired(rows)
    evaluation = folder / "evaluation"
    write_csv(evaluation / "metrics_by_seed.csv", seed_rows)
    write_csv(evaluation / "metrics.csv", combined)
    write_csv(evaluation / "paired_deltas.csv", differences)

    spatial = {row["arm"]: row for row in combined if row["split"] == "evaluation" and row["view"] == "XYZ"}
    report = [
        "# 石拉乌素 1208 第一轮空间预测配对实验", "",
        f"CUDA 训练完成 {len(reports)} 次。所有神经网络共用分期、XYZ 网格和每个种子的初始参数。"
        "以验证期的联合空间损失选轮，再对留后的 2023 年 4–7 月逐事件评分。",
        "",
        "| 分期 | 合格日 | C+D 活动日 | C+D 事件 |",
        "|---|---:|---:|---:|",
    ]
    split_labels = {"train": "训练", "validation": "验证", "evaluation": "留后评价"}
    for split, count in sizes.items():
        report.append(f"| {split_labels[split]} | {count['calendar_days']} | {count['positive_days']} | {count['cd_events']} |")
    report.extend([
        "", "## XYZ 留后评价", "",
        "每个模型的事件分母为 105。神经网络取三个种子指标的平均值，两个历史热点直接累计前 9 日的原始事件格。",
        "",
        "| 方案 | 密度 NLL ↓ | 5% 体积命中 ↑ | 5% 均距 m ↓ | 10% 体积命中 ↑ | 10% 均距 m ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for arm, label in LABELS.items():
        r = spatial[arm]
        report.append(f"| {label} | {r['density_nll']:.5f} | {r['hit_5']:.2%} | {r['distance_5_m']:.2f} "
                      f"| {r['hit_10']:.2%} | {r['distance_10_m']:.2f} |")
    report.extend([
        "", "## 同事件配对增量", "",
        "差值为后一步减前一步。月块区间只反映现有四个月内的波动。距离包含命中事件的零距离。",
        "",
        "| 后一步／前一步 | Δ 密度 NLL | 月块区间 | Δ 5% 命中（百分点） | Δ 5% 均距 m | Δ 10% 命中（百分点） |",
        "|---|---:|---|---:|---:|---:|",
    ])
    for r in differences:
        if r["split"] != "evaluation" or r["view"] != "XYZ":
            continue
        low, high = r["delta_density_nll_ci95_low"], r["delta_density_nll_ci95_high"]
        report.append(f"| {LABELS[r['left_arm']]}／{LABELS[r['right_arm']]} | {r['delta_density_nll']:+.5f} "
                      f"| [{low:+.5f}, {high:+.5f}] | "
                      f"{100 * r['delta_hit_5']:+.2f} | {r['delta_distance_5_m']:+.2f} | {100 * r['delta_hit_10']:+.2f} |")
    report.extend([
        "", "XY、XZ、YZ 的面积命中、各种子分值、逐事件结果和完整配对差值均见 `evaluation/`。",
        "",
        "本轮输出条件空间概率。留后样本均为 C 级。工作面进尺使用 D−8 至 D−2 的历史资料，"
        "K47 使用按原始标高水平延伸的单孔代理。SOS Z 和 K47 标高的精确垂向联测仍待核。"
        "全目录描述性 XYZ 格网用于本轮探索。动态层位和计数场联合训练保留为独立实验。",
    ])
    notice = folder / "阶段小结.md"
    temporary = notice.with_suffix(".md.tmp")
    temporary.write_text("\n".join(report) + "\n", encoding="utf-8")
    temporary.replace(notice)
