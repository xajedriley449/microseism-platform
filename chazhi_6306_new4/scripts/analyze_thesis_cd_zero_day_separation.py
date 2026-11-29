"""只读分析：原论文 direct_xyz seed42 对 CD 空日/发生日的总量区分。

仅读取既有 daily_predictions.csv 和已验收 daily_counts.csv；不加载模型，
不调用任何推理或训练入口。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/rect5m_xyz_main/daily_predictions.csv"
AUDIT = ROOT / "results/cd_empty_window_audit_v1/daily_counts.csv"
PAPER_CODE = ROOT / "src/formal_reporting.py"
PAPER_MANIFEST = ROOT / "results/rect5m_xyz_main/paper_figures/figure_manifest.csv"
OUT = ROOT / "results/thesis_cd_zero_day_separation_v1"
SPLITS = ("validation", "evaluation")
FIXED_MU = (0.1, 0.5, 1.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refuse empty CSV: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    ranks = pd.Series(score).rank(method="average").to_numpy(float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Non-interpolated AP, grouping tied scores before each PR step."""
    order = np.argsort(-score, kind="mergesort")
    ys, ss = y[order], score[order]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tp = np.cumsum(ys)[ends]
    fp = (ends + 1) - tp
    recall = tp / y.sum()
    precision = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def confusion(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = score >= threshold
    return {
        "threshold_muCD": float(threshold),
        "threshold_p_event": float(-math.expm1(-threshold)),
        "tn": int(((y == 0) & ~pred).sum()),
        "fp": int(((y == 0) & pred).sum()),
        "fn": int(((y == 1) & ~pred).sum()),
        "tp": int(((y == 1) & pred).sum()),
        "alarm_days": int(pred.sum()),
        "precision": float(y[pred].mean()) if pred.any() else 0.0,
        "recall": float(pred[y == 1].mean()),
    }


def choose_validation_threshold(y: np.ndarray, score: np.ndarray) -> dict:
    candidates = np.unique(score)
    rows = [confusion(y, score, float(t)) for t in candidates]
    eligible = [r for r in rows if r["recall"] >= 0.8 - 1e-12]
    # 预注册目标：precision最高；平手取更高阈值（更少报警），再取更高召回。
    best = max(eligible, key=lambda r: (r["precision"], r["threshold_muCD"], r["recall"]))
    return best


def distribution_rows(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for split in SPLITS:
        q = frame[frame.split == split]
        for label, group in (("CD=0", q[q.y == 0]), ("CD>0", q[q.y == 1])):
            a = group.muCD.to_numpy(float)
            vals = np.quantile(a, [0, .1, .25, .5, .75, .9, 1])
            rows.append({
                "split": split, "truth_group": label, "n_days": len(a),
                "mean_muCD": float(a.mean()), "min_muCD": vals[0],
                "p10_muCD": vals[1], "p25_muCD": vals[2],
                "median_muCD": vals[3], "p75_muCD": vals[4],
                "p90_muCD": vals[5], "max_muCD": vals[6],
            })
    return rows


def reliability_rows(frame: pd.DataFrame) -> list[dict]:
    rows = []
    edges = np.linspace(0, 1, 11)
    for split in SPLITS:
        q = frame[frame.split == split]
        idx = np.minimum(np.searchsorted(edges, q.p_event, side="right") - 1, 9)
        for k in range(10):
            z = q[idx == k]
            rows.append({"split": split, "bin_left": edges[k], "bin_right": edges[k + 1],
                         "n_days": len(z), "mean_p_event": float(z.p_event.mean()) if len(z) else "NA",
                         "observed_positive_fraction": float(z.y.mean()) if len(z) else "NA"})
    return rows


def make_plot(frame: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    colors = {0: "#4c78a8", 1: "#e45756"}
    names = {0: "CD=0", 1: "CD>0"}
    for col, split in enumerate(SPLITS):
        q = frame[frame.split == split]
        ax = axes[0, col]
        for y in (0, 1):
            a = np.sort(q.loc[q.y == y, "muCD"].to_numpy(float))
            ax.step(a, np.arange(1, len(a) + 1) / len(a), where="post", color=colors[y], label=f"{names[y]} (n={len(a)})")
        ax.set(xlabel="predicted μC+μD (events/day)", ylabel="ECDF", title=split)
        ax.grid(alpha=.25); ax.legend(frameon=False)
        ax = axes[1, col]
        vals = [q.loc[q.y == y, "muCD"].to_numpy(float) for y in (0, 1)]
        bp = ax.boxplot(vals, labels=[names[0], names[1]], showfliers=True, patch_artist=True)
        for patch, y in zip(bp["boxes"], (0, 1)): patch.set_facecolor(colors[y]); patch.set_alpha(.55)
        ax.set(ylabel="predicted μC+μD (events/day)", title=f"{split}: same linear y scale")
        ax.grid(axis="y", alpha=.25)
    ymax = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]: ax.set_ylim(0, ymax)
    fig.suptitle("Frozen direct_xyz seed42: CD occurrence separation")
    fig.savefig(OUT / "muCD_zero_vs_positive.png", dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(SOURCE, encoding="utf-8-sig")
    raw["seed_num"] = pd.to_numeric(raw.seed, errors="coerce")
    q = raw[(raw.model == "direct_xyz") & (raw.seed_num == 42) &
            raw.split.isin(SPLITS) & raw.level.isin(["C", "D", "C+D"])].copy()
    if q.duplicated(["date", "split", "level"]).any():
        raise AssertionError("duplicate date/split/level rows")
    pivot_obs = q.pivot(index=["date", "split"], columns="level", values="observed")
    pivot_mu = q.pivot(index=["date", "split"], columns="level", values="predicted_mu")
    if not np.array_equal(pivot_obs["C+D"].to_numpy(), (pivot_obs.C + pivot_obs.D).to_numpy()):
        raise AssertionError("observed C+D is not C + D")
    mu_error = np.abs(pivot_mu["C+D"] - pivot_mu.C - pivot_mu.D)
    if float(mu_error.max()) > 1e-6:
        raise AssertionError("predicted C+D is not muC + muD")

    daily = pd.DataFrame({
        "date": pivot_obs.index.get_level_values("date"),
        "split": pivot_obs.index.get_level_values("split"),
        "true_NC": pivot_obs.C.to_numpy(int), "true_ND": pivot_obs.D.to_numpy(int),
        "muC": pivot_mu.C.to_numpy(float), "muD": pivot_mu.D.to_numpy(float),
        "muCD": pivot_mu["C+D"].to_numpy(float),
    })
    daily["y"] = ((daily.true_NC + daily.true_ND) > 0).astype(int)
    daily["p_event"] = -np.expm1(-daily.muCD)

    audit = pd.read_csv(AUDIT, encoding="utf-8-sig").rename(columns={"period": "split"})
    aq = audit[audit["split"].isin(SPLITS)][["date", "split", "C", "D"]]
    merged = daily.merge(aq, on=["date", "split"], how="left", validate="one_to_one")
    if merged[["C", "D"]].isna().any().any() or not np.array_equal(merged.true_NC, merged.C) or not np.array_equal(merged.true_ND, merged.D):
        raise AssertionError("daily predictions do not align with accepted empty-window audit")

    daily.insert(0, "source_daily_predictions_sha256", sha256(SOURCE))
    daily.to_csv(OUT / "frozen_daily_cd.csv", index=False, encoding="utf-8-sig")
    distributions = distribution_rows(daily)
    write_csv(OUT / "distribution_summary.csv", distributions)

    occurrence = []
    for split in SPLITS:
        z = daily[daily.split == split]
        y, score, prob = z.y.to_numpy(int), z.muCD.to_numpy(float), z.p_event.to_numpy(float)
        eps = np.finfo(float).eps
        occurrence.append({
            "split": split, "n_days": len(z), "positive_days": int(y.sum()),
            "positive_prevalence": float(y.mean()), "roc_auc_muCD": roc_auc(y, score),
            "average_precision_muCD": average_precision(y, score),
            "brier_p_event": float(np.mean((prob - y) ** 2)),
            "logloss_p_event": float(np.mean(-(y * np.log(np.clip(prob, eps, 1)) + (1-y) * np.log(np.clip(1-prob, eps, 1))))),
        })
    write_csv(OUT / "occurrence_metrics.csv", occurrence)

    threshold_rows = []
    for split in SPLITS:
        z = daily[daily.split == split]; y = z.y.to_numpy(int); score = z.muCD.to_numpy(float)
        for t in FIXED_MU:
            r = confusion(y, score, t); r.update({"split": split, "rule": f"fixed_mu_{t:g}"}); threshold_rows.append(r)
        r = confusion(y, score, math.log(2)); r.update({"split": split, "rule": "primary_p_event_0.5"}); threshold_rows.append(r)
        r = confusion(y, score, math.inf); r.update({"split": split, "rule": "hard_always_zero"}); threshold_rows.append(r)
    vz = daily[daily.split == "validation"]
    selected = choose_validation_threshold(vz.y.to_numpy(int), vz.muCD.to_numpy(float))
    for split in SPLITS:
        z = daily[daily.split == split]
        r = confusion(z.y.to_numpy(int), z.muCD.to_numpy(float), selected["threshold_muCD"])
        r.update({"split": split, "rule": "validation_selected_recall_ge_0.8_max_precision"}); threshold_rows.append(r)
    write_csv(OUT / "thresholds.csv", threshold_rows)
    write_csv(OUT / "reliability.csv", reliability_rows(daily))
    make_plot(daily)

    fixed_descriptive = []
    for split in SPLITS:
        z = daily[daily.split == split]
        for t in FIXED_MU:
            fixed_descriptive.append({"split": split, "mu_threshold": t,
                "empty_days_at_or_above": int(((z.y == 0) & (z.muCD >= t)).sum()),
                "empty_days_total": int((z.y == 0).sum()),
                "positive_days_below": int(((z.y == 1) & (z.muCD < t)).sum()),
                "positive_days_total": int((z.y == 1).sum())})
    write_csv(OUT / "fixed_threshold_descriptives.csv", fixed_descriptive)

    eval_selected = next(r for r in threshold_rows if r["split"] == "evaluation" and r["rule"].startswith("validation_selected"))
    summary = {
        "scope": "existing direct_xyz seed42 daily predictions only; training=0; model_forward=0",
        "source": str(SOURCE.relative_to(ROOT)), "source_sha256": sha256(SOURCE),
        "checkpoint_sha256_from_cache_key": json.loads((ROOT / "results/rect5m_xyz_main/evaluation_cache/direct_xyz_seed42_validation.json").read_text(encoding="utf-8"))["key"]["checkpoint_sha256"],
        "validation_selected_threshold": selected,
        "historical_evaluation_at_frozen_threshold": eval_selected,
        "color_scale_audit": {
            "actual_generator": "src/formal_reporting.py lines 81-87",
            "quantity": "C+D expected count per projection cell (lambda_C + lambda_D projected by summation)",
            "normalization": "linear vmin=0; no per-panel probability normalization",
            "setting": "one vmax per projection, maximized over all case_store dates and methods",
            "cross_date_capability": True,
            "actual_paper_case_dates": ["2023-06-09"],
            "cross_date_comparison_present": False,
            "conclusion": "代码会跨case_store日期固定色标，但正式paper_figures仅一个案例日，故现有空间图不能展示或验证空日与发生日的跨日期幅度差异。逐日总量图使用共同数值y轴，可忠实显示muCD时间变化。",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "summary.csv", [{"split": r["split"], **r} for r in occurrence])
    checks = {
        "status": "passed", "rows": len(daily), "unique_dates": int(daily.date.nunique()),
        "split_days": daily.groupby("split").size().to_dict(),
        "split_cd_events": daily.assign(n=daily.true_NC + daily.true_ND).groupby("split").n.sum().astype(int).to_dict(),
        "split_positive_days": daily.groupby("split").y.sum().astype(int).to_dict(),
        "max_abs_muCD_minus_muC_minus_muD": float(mu_error.max()),
        "audit_daily_counts_exact_match": True, "duplicate_keys": 0,
        "frozen_daily_bytes": (OUT / "frozen_daily_cd.csv").stat().st_size,
        "source_sha256_unchanged_during_run": sha256(SOURCE),
        "paper_generator_sha256": sha256(PAPER_CODE), "paper_manifest_sha256": sha256(PAPER_MANIFEST),
        "training_runs": 0, "model_forward_runs": 0,
    }
    (OUT / "numeric_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")

    dist = {(r["split"], r["truth_group"]): r for r in distributions}
    met = {r["split"]: r for r in occurrence}
    lines = [
        "# 原论文冻结预测：空日与CD发生日能否区分", "",
        "> 只读分析既有 `direct_xyz seed42` 逐日预测；训练0、模型前向0。后期为已查看的历史评价，不称独立盲测。监测完整性仍pending，记录空日不等于确认无物理事件。", "",
        "## 直接回答", "",
    ]
    for split, cn in (("validation", "2022验证期"), ("evaluation", "历史评价期")):
        a, b, m = dist[(split, "CD=0")], dist[(split, "CD>0")], met[split]
        lines.append(f"- **{cn}**：CD=0日 μCD 中位数 {a['median_muCD']:.4f}（P10–P90 {a['p10_muCD']:.4f}–{a['p90_muCD']:.4f}，n={a['n_days']}）；CD>0日中位数 {b['median_muCD']:.4f}（P10–P90 {b['p10_muCD']:.4f}–{b['p90_muCD']:.4f}，n={b['n_days']}）。ROC-AUC={m['roc_auc_muCD']:.4f}，AP={m['average_precision_muCD']:.4f}（正日率={m['positive_prevalence']:.4f}）。")
    lines += ["", f"验证期在召回≥80%的候选中选择precision最高阈值：μCD≥{selected['threshold_muCD']:.6g}（p_event≥{selected['threshold_p_event']:.6g}）。冻结后用于历史评价期：TN={eval_selected['tn']}、FP={eval_selected['fp']}、FN={eval_selected['fn']}、TP={eval_selected['tp']}，即**误报{eval_selected['fp']}日、漏报{eval_selected['fn']}日**，报警{eval_selected['alarm_days']}日。", "",
        "两组分布明显重叠与否应结合 `muCD_zero_vs_positive.png`、分位数及AUC/AP判断；阈值结果不是新模型或校准结果。`p_event=1-exp(-muCD)` 只是在泊松计数假设下推导，Brier/logloss与可靠性表不证明该假设已校准。", "",
        "## 跨日期色标核查", "",
        "- 原论文案例生成器是 `src/formal_reporting.py:81-87`。绘制量为 C+D **期望次数/投影格**，即 λC+λD 的三维场求和投影；不是把空间概率逐日重新归一后显示。",
        "- 每个投影采用线性 `vmin=0`，`vmax` 对 `case_store` 中全部日期和全部方法取共同最大值，因此若有多个案例日，代码逻辑会跨日期固定该投影色标。",
        "- 但正式 `paper_figures` 只有 **2023-06-09** 一个案例日，所以现有空间图只保证同日三方法共享色标，并不能实际比较空日与发生日的跨日期幅度。没有调用模型补图。`daily_total_CplusD` 是总量折线且共享同一y轴，可忠实呈现日期间 μCD 差异。", "",
        "## 文件", "", "逐日轻量表、分布、发生指标、阈值混淆、可靠性、固定阈值描述、静态图及数值检查均在本目录。完成后停止。"
    ]
    (OUT / "README_中文.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "output": str(OUT), "metrics": occurrence,
                      "selected_threshold": selected, "evaluation": eval_selected}, ensure_ascii=False))


if __name__ == "__main__":
    main()
