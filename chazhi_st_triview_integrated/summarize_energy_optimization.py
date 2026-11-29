"""Pair energy optimization outputs and produce one paper-decision audit."""

from pathlib import Path

import numpy as np
import pandas as pd

from direct_energy_data import THRESHOLDS
from summarize_direct_energy import BUDGETS, block_samples, limits, paired_ratio, show_interval


ROOT = Path(__file__).resolve().parent
DIRECT = ROOT / "direct_energy_experiment"
OUTPUT = ROOT / "energy_optimization"
LABELS = {
    "direct_energy": "三视图独立能量 CNN",
    "independent": "能量多窗三维核场",
    "mining_aligned": "能量核场＋滞后采动",
    "blend": "次数场＋能量核场",
    "guarded_marks": "次数场＋分档强度",
}


def event_index(scores):
    return scores.set_index(["date", "event_id"], verify_integrity=True).sort_index()


def by_day(values, dates):
    return values.groupby(level="date").sum().reindex(dates, fill_value=0.).to_numpy()


def scores_for(site, name, reference, candidate, dates):
    candidate = event_index(candidate)
    pd.testing.assert_index_equal(candidate.index, reference.index)
    np.testing.assert_array_equal(candidate.observed_j.to_numpy(), reference.observed_j.to_numpy())
    weights = reference.observed_j
    observed = by_day(weights, dates)
    positive = observed > 0

    def values(data, column):
        weighted_sum = by_day(data[column] * weights, dates)
        return np.divide(weighted_sum, observed, where=positive, out=np.zeros(len(dates)))

    metrics = []
    for column in ("nll_mass", *(f"hit_{budget:g}" for budget in BUDGETS)):
        ref = values(reference, column)
        new = values(candidate, column)
        loss = column == "nll_mass"
        pooled = paired_ratio(ref, new, observed, dates, loss)
        mean_day = paired_ratio(ref, new, positive, dates, loss)
        metrics.append({"site": site, "model": name, "metric": column, "sample_events": len(weights),
                        **pooled, "mean_positive_day_gain": mean_day["gain"],
                        "mean_positive_day_ci_low": mean_day["ci_low"],
                        "mean_positive_day_ci_high": mean_day["ci_high"]})
    return metrics


def read_spatial(site):
    path = DIRECT / site
    old = pd.read_csv(path / "spatial_events.csv", dtype={"event_id": str}, float_precision="round_trip")
    calendar = pd.read_csv(path / "daily.csv").query("split == 'eval'").date
    frozen = event_index(old[old.model.eq("frozen_count_share")])
    candidates = {"direct_energy": old[old.model.eq("direct_energy")]}
    for name in ("independent", "mining_aligned", "blend"):
        filename = OUTPUT / name / site / "events.csv"
        if filename.is_file():
            candidates[name] = pd.read_csv(filename, dtype={"event_id": str}, float_precision="round_trip")
    filename = OUTPUT / f"hybrid_{site}" / "evaluation_events.csv"
    if filename.is_file():
        archive = pd.read_csv(filename, dtype={"event_id": str}, float_precision="round_trip")
        candidates["guarded_marks"] = archive[archive.model.eq("guarded_marks")]
    result = []
    for name, score in candidates.items():
        result.extend(scores_for(site, name, frozen, score, calendar))
    return result


def read_daily():
    all_days = pd.read_csv(OUTPUT / "daily_metrics.csv", dtype={"site": str})
    result = all_days[all_days.role.eq("selected") & all_days.split.eq("evaluation")]
    if len(result) != len(THRESHOLDS):
        raise ValueError("Expected one validation-selected evaluation row per workface")
    return result


def joint_6306():
    daily = pd.read_csv(OUTPUT / "daily_predictions.csv", dtype={"site": str})
    daily = daily.query("site == '6306' and role == 'selected' and split == 'evaluation'").sort_values("date")
    events = pd.read_csv(OUTPUT / "hybrid_6306/evaluation_events.csv", float_precision="round_trip")
    issues = daily.set_index("date")
    truth = issues.actual_j.to_numpy()
    reference = event_index(events.query("model == 'count_share'"))
    hybrid = event_index(events.query("model == 'guarded_marks'"))
    pd.testing.assert_index_equal(reference.index, hybrid.index)
    np.testing.assert_array_equal(reference.observed_j, hybrid.observed_j)
    np.testing.assert_allclose(by_day(reference.observed_j, issues.index), truth, atol=1e-6, rtol=1e-12)
    location_gain = by_day((reference.nll_mass - hybrid.nll_mass) * reference.observed_j, issues.index)
    report = []
    for floor in (1., 100., 1000.):
        pred = issues.predicted_j.to_numpy() + floor
        base = issues.history9_j.to_numpy() + floor
        # The observed-field entropy cancels in the paired generalized KL difference.
        daily_gain = base - pred - truth * np.log(base / pred)
        joint_gain = daily_gain + location_gain
        sample, blocks = block_samples(np.column_stack([joint_gain, np.ones(len(issues))]), issues.index)
        low, high = limits(sample[:, 0] / sample[:, 1])
        report.append({"daily_floor_j": floor, "days": len(issues), "blocks": blocks,
                       "joint_gain_j_per_day": joint_gain.mean(), "joint_ci_low_j_per_day": low,
                       "joint_ci_high_j_per_day": high, "daily_gain_j_per_day": daily_gain.mean(),
                       "spatial_gain_j_per_day": location_gain.mean(),
                       "joint_gain_without_peak_j_per_day": np.delete(joint_gain, truth.argmax()).mean()})
    return pd.DataFrame(report)


def write_report(spatial, daily, joint):
    report = [
        "# 次日累计能量场优化复核", "",
        "比较对象为固定研究域内的次日达标事件累计能量。6306、1208 使用 10,000 J，7303、7304 使用 5,000 J。所有对照沿用原留后日期、各面既定网格和同一事件目录。现有留后期曾用于发现直接模型的问题，本次是回顾性复核。", "",
        "## 日总量", "",
        "用训练期滚动留段缩小候选范围。验证期只选一个方案进入留后评价。留后 MAE 和 RMSE 的分母均包含零达标日。误差列为九日原始能量均值→选中方法，单位为 kJ/日。", "",
        "| 工作面 | MAE | RMSE | MAE 增益 95% 区间 | RMSE 增益 95% 区间 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in daily.itertuples():
        report.append(f"| {row.site} | {row.baseline_mae_kj:.2f}→{row.mae_kj:.2f} | "
                      f"{row.baseline_rmse_kj:.2f}→{row.rmse_kj:.2f} | "
                      f"{show_interval(row.mae_ci_low_kj, row.mae_ci_high_kj)} | "
                      f"{show_interval(row.rmse_ci_low_kj, row.rmse_ci_high_kj)} |")
    report += [
        "", "## 三维能量分配", "",
        "空间计算中先归一成能量份额。NLL 越小越好，1% 为固定物理体积预算捕获的实测能量比例。每项与原次数份额逐震配对，按实测 J 加权，区间用 14 个自然日为一块成对重抽样。NLL 增益为次数场减候选，捕获增益为候选减次数场。", "",
        "| 工作面 | 方法 | NLL 次数→候选 | NLL 增益 95% 区间 | 1% 捕获 次数→候选 | 捕获增益 95% 区间（百分点） |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (site, name), group in spatial.groupby(["site", "model"], sort=False):
        by = group.set_index("metric")
        nll = by.loc["nll_mass"]
        hit = by.loc["hit_0.01"]
        report.append(f"| {site} | {LABELS[name]} | {nll.reference:.3f}→{nll.direct:.3f} | "
                      f"{show_interval(nll.ci_low, nll.ci_high)} | {hit.reference:.1%}→{hit.direct:.1%} | "
                      f"{show_interval(hit.ci_low, hit.ci_high, 100)} |")
    report += [
        "", "## 6306 完整能量场", "",
        "对照为前九日能量均值乘原次数份额，组合方案为验证期选定的截尾指数平滑总量乘高程分档能量份额。将两场与同一实测能量场比较，用广义 KL 差值核对合成后能否同时受益。两种预计总量同加常数，处理预测为零时的对数项。", "",
        "| 两场共同加到总量的常数（J） | 联合损失改善（kJ/日） | 95% 区间 | 剔除最大能量日后改善（kJ/日） |",
        "|---|---:|---:|---:|",
    ]
    for row in joint.itertuples():
        report.append(f"| {row.daily_floor_j:g} | {row.joint_gain_j_per_day/1000:.2f} | "
                      f"{show_interval(row.joint_ci_low_j_per_day, row.joint_ci_high_j_per_day, .001)} | "
                      f"{row.joint_gain_without_peak_j_per_day/1000:.2f} |")
    report += ["", "保留 6306 组合方案作为论文中的回顾性补充试验。独立能量空间模型在 6306 的配对评分较弱。1208 和赵楼两面均缺少同时改善日总量和空间份额的证据。", "",
               "[协议和旧模型误差审计](protocol_audit.md) · [日总量结果](daily_report.md) · "
               "[完整空间评分](spatial_paired_metrics.csv) · [6306 联合评分](joint_6306_metrics.csv)", ""]
    (OUTPUT / "四面能量优化复核.md").write_text("\n".join(report), encoding="utf-8")


def main():
    spatial = pd.DataFrame(row for site in THRESHOLDS for row in read_spatial(site))
    daily = read_daily()
    joint = joint_6306()
    spatial.to_csv(OUTPUT / "spatial_paired_metrics.csv", index=False, encoding="utf-8-sig")
    joint.to_csv(OUTPUT / "joint_6306_metrics.csv", index=False, encoding="utf-8-sig")
    write_report(spatial, daily, joint)
    print(spatial[spatial.metric.eq("nll_mass")][["site", "model", "gain", "ci_low", "ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()

