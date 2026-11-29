"""Create the four-face thesis comparison and a prose-ready evidence table."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from report_plots import plot_setup


FACES = ("6306", "1208", "7303", "7304")
METRICS = {"xyz_nll": "XYZ", "xy_nll": "XY", "xz_nll": "XZ", "yz_nll": "YZ"}
COLORS = ("#133c65", "#207872", "#b3583a", "#73619b")
REFERENCE, STAT, XY_ONLY, TRI = "reference_3d", "stat_joint", "xy_only", "triview"
MODEL_TITLES = {REFERENCE: "逐震三维参考场", STAT: "固定权重混合", XY_ONLY: "XY加权混合", TRI: "三视图加权混合"}
COMPARATORS = (XY_ONLY, STAT, REFERENCE)
SINGLE_VIEWS = {"xz_only": "XZ加权混合", "yz_only": "YZ加权混合"}


def read_tables(assessment):
    summary = pd.read_csv(assessment / "summary.csv", dtype={"site": str})
    pairs = pd.read_csv(assessment / "paired_14d.csv", dtype={"site": str})
    summary = summary[summary.model.isin(MODEL_TITLES | SINGLE_VIEWS)].set_index(["site", "model"]).sort_index()
    scope = ["unit", "comparison", "reference", "site", "metric"]
    pairs = pairs.set_index(scope).sort_index()
    if not summary.index.is_unique or not pairs.index.is_unique:
        raise ValueError("Expected a single evaluated cohort per model, face and paired contrast")
    for site in FACES:
        part = summary.loc[site].loc[list(MODEL_TITLES | SINGLE_VIEWS)]
        if part.events.nunique() != 1 or part.scored_days.nunique() != 1:
            raise ValueError(f"Model evaluations for {site} have different denominators")
        for comparator in (*COMPARATORS, *SINGLE_VIEWS):
            for metric in METRICS:
                p = pairs.loc[("event", TRI, comparator, site, metric)]
                np.testing.assert_allclose(p.delta, part.loc[TRI, metric] - part.loc[comparator, metric], atol=1e-7)
                if int(p.n) != int(part.loc[TRI, "events"]):
                    raise ValueError(f"Event counts differ for {site} {comparator} {metric}")
    return summary, pairs


def contrast_rows(pairs, comparator):
    return pairs.loc[("event", TRI, comparator)].reindex(
        pd.MultiIndex.from_product([FACES, list(METRICS)], names=["site", "metric"])
    )


def draw_figure(summary, pairs, assessment, pdf):
    from matplotlib.lines import Line2D

    plt = plot_setup()
    fig = plt.figure(figsize=(14.4, 8.25), layout="constrained")
    design = fig.add_gridspec(4, 3, height_ratios=[.15, 2.4, 1.0, .16])
    proj_legend = fig.add_subplot(design[0, :])
    proj_legend.set_axis_off()
    forest = [fig.add_subplot(design[1, 0])]
    for col in (1, 2):
        forest.append(fig.add_subplot(design[1, col], sharey=forest[0]))
    bars = fig.add_subplot(design[2, :])
    model_legend = fig.add_subplot(design[3, :])
    model_legend.set_axis_off()
    fig.suptitle("三视图混合在四个留出工作面上的检验", fontsize=16, fontweight="bold")
    fig.get_layout_engine().set(h_pad=.10, w_pad=.09, hspace=.04)
    deltas = {arm: contrast_rows(pairs, arm) for arm in COMPARATORS}
    group_locations = np.arange(len(FACES))[::-1] * 1.25
    line_offsets = np.array([.36, .12, -.12, -.36])
    for ax, arm in zip(forest, COMPARATORS, strict=True):
        panel = deltas[arm]
        bound = max(.02, 1.14 * np.nanmax(np.abs(panel[["delta", "q025", "q975"]].to_numpy())))
        ax.axvspan(-bound, 0, color="#eef5f2", zorder=-4)
        ax.axvline(0, color="#63717c", linewidth=.9)
        for y in group_locations[:-1] - .625:
            ax.axhline(y, color="#dee4e6", linewidth=.75)
        for i, site in enumerate(FACES):
            for (metric, label), y, color in zip(METRICS.items(), group_locations[i] + line_offsets, COLORS, strict=True):
                row = panel.loc[site, metric]
                if not np.isfinite(row.delta):
                    continue
                if np.isfinite([row.q025, row.q975]).all():
                    ax.hlines(y, row.q025, row.q975, linewidth=1.45, color=color)
                    ax.scatter(row.delta, y, color=color, s=24, zorder=3)
                else:
                    ax.scatter(row.delta, y, edgecolor=color, facecolor="white", linewidth=.9, s=23, zorder=3)
        ax.set(xlim=(-bound, bound), ylim=(-.6, group_locations[0] + .6),
               xlabel="每震 NLL 差值　← 三视图较低", title=f"三视图相对{MODEL_TITLES[arm]}")
        ax.set_yticks(group_locations, [f"{s}  ({int(summary.loc[(s, TRI), 'events'])} 起)" for s in FACES])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(alpha=.18)
    for ax in forest[1:]:
        ax.tick_params(axis="y", labelleft=False)
    handles = [Line2D([0], [0], color=color, marker="o", markersize=4, label=label)
               for color, label in zip(COLORS, METRICS.values(), strict=True)]
    proj_legend.legend(handles=handles, loc="center", ncol=4, fontsize=9, frameon=False)
    positions = np.arange(len(FACES))
    for offset, (model, title), color in zip((-.29, -.095, .095, .29), MODEL_TITLES.items(),
                                            ("#a8b9c5", "#8581a0", "#4a819a", "#007768"), strict=True):
        metrics = summary.xs(model, level="model").reindex(FACES)
        shares = 100. * metrics.hit_5 / metrics.events
        handles = bars.bar(positions + offset, shares, width=.17, label=title, color=color)
        bars.bar_label(handles, labels=[str(int(n)) for n in metrics.hit_5], fontsize=9, padding=2)
    bars.set_xticks(positions, FACES)
    plotted = summary.loc[summary.index.get_level_values("model").isin(MODEL_TITLES)]
    ymax = max(10., 100. * (plotted.hit_5 / plotted.events).max())
    bars.set(title="最高风险 5% 物理体积的逐震命中", ylabel="命中比例 (%)", ylim=(0, min(115, 1.22 * ymax)))
    bars.spines[["top", "right"]].set_visible(False)
    bars.grid(axis="y", alpha=.16)
    bars.set_axisbelow(True)
    h, l = bars.get_legend_handles_labels()
    model_legend.legend(h, l, loc="center", ncol=4, fontsize=9, frameon=False)
    fig.supxlabel("各对照的横轴范围不同。线段为配对 95% 区间，柱上数字是实际命中事件数。", fontsize=9)
    fig.savefig(assessment / "四面三视图定位与体积覆盖.png", dpi=170, bbox_inches="tight")
    if pdf:
        fig.savefig(assessment / "四面三视图定位与体积覆盖.pdf", bbox_inches="tight")
    plt.close(fig)


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def estimate(row):
    if np.isfinite([row.q025, row.q975]).all():
        return f"{signed(row.delta)} [{signed(row.q025)}, {signed(row.q975)}]"
    return f"{signed(row.delta)}（区间样本不足）"


def supported(rows):
    negative = [f for f in FACES if rows.loc[f].q975 < 0]
    positive = [f for f in FACES if rows.loc[f].q025 > 0]
    insufficient = [f for f in FACES if not np.isfinite([rows.loc[f].q025, rows.loc[f].q975]).all()]
    inconclusive = [f for f in FACES if f not in negative and f not in positive and f not in insufficient]
    return {"的NLL下降": negative, "的NLL上升": positive, "的区间跨零": inconclusive, "的区间样本不足": insufficient}


def write_results(summary, pairs, assessment):
    from textwrap import dedent

    header = dedent("""
        # 整面留一验证结果

        以6306、1208、7303、7304依次作为完整留出面，其余三个面用于训练及参数选择。6306和1208采用10 kJ阈值，7303和7304采用5 kJ阈值。整面留一考察空间迁移，允许供体工作面的日历日期晚于目标面。表中使用各模型共有的可评分日和目标事件，比较给定当日发生目标事件时的位置预测。NLL越小，模型分给实测震源所在格的概率质量越高。

        对目标日D，各模型读取D−8至D−2范围内可用的同一份真实XYZ目录。分别比较单一逐震三维核密度参考场、固定权重混合、根据XY特征动态加权和根据XY/XZ/YZ三视图特征动态加权。各混合模型共用三维候选场。原论文的三视图卷积循环网络对应已采面的本地训练，本轮用三视图的历史统计量恢复相同的XYZ输出任务并检验跨面迁移。每个模型输出同一20 m体素网格上的XYZ位置概率，二维结果由三维场求边缘概率获得。输入特征使用历史点的相对差异与离散程度，保留各面原始高程坐标用于输出。5%指按概率密度从高到低选取的三维物理体积。配对区间按14个日历日成块重抽，单面区间未作多重比较校正。

        | 留出面 | 评分日 | 事件 | 参考场 XYZ NLL | 固定混合 XYZ NLL | XY混合 XYZ NLL | 三视图混合 XYZ NLL | 最高风险5%体积命中，参考→固定→XY→三视图 |
        |---|---:|---:|---:|---:|---:|---:|---|
        """)
    xyz = {ref: contrast_rows(pairs, ref).xs("xyz_nll", level="metric") for ref in COMPARATORS}
    lines = [header.strip()]
    for site in FACES:
        base, fixed, xy, tri = (summary.loc[site, m] for m in MODEL_TITLES)
        hits = " → ".join(str(int(k.hit_5)) for k in (base, fixed, xy, tri))
        lines.append(f"| {site} | {int(tri.scored_days)} | {int(tri.events)} | {base.xyz_nll:.3f} | {fixed.xyz_nll:.3f} | "
                     f"{xy.xyz_nll:.3f} | {tri.xyz_nll:.3f} | {hits} / {int(tri.events)} |")
    lines.extend(["", "配对比较的方向为三视图减对应对照，负值表示三视图评分更低。",
                  "", "| 留出面 | XYZ 三视图减XY | XYZ 三视图减固定混合 | XYZ 三视图减参考场 |",
                  "|---|---|---|---|"])
    for site in FACES:
        columns = [estimate(xyz[ref].loc[site]) for ref in COMPARATORS]
        lines.append(f"| {site} | " + " | ".join(columns) + " |")
    lines.append("")
    for ref in COMPARATORS:
        groups = supported(xyz[ref])
        decisions = [f"{'、'.join(faces)}{kind}" for kind, faces in groups.items() if faces]
        lines.append(f"- 三视图相对{MODEL_TITLES[ref]}的XYZ评分，" + "，".join(decisions) + "。")
    lines.extend(["", "XY、XZ和YZ的配对结果如下。比较方向为三视图减XY加权混合。",
                  "", "| 留出面 | XY | XZ | YZ |", "|---|---|---|---|"])
    xy = contrast_rows(pairs, XY_ONLY)
    for site in FACES:
        columns = [estimate(xy.loc[site, k]) for k in ("xy_nll", "xz_nll", "yz_nll")]
        lines.append(f"| {site} | " + " | ".join(columns) + " |")
    lines.extend(["", "另与单个垂向剖面加权作对照，仍以XYZ每震NLL评分。", "",
                  "| 留出面 | XZ混合 XYZ NLL | YZ混合 XYZ NLL | XYZ 三视图减XZ | XYZ 三视图减YZ |",
                  "|---|---:|---:|---|---|"])
    for site in FACES:
        xz, yz = (summary.loc[site, m] for m in SINGLE_VIEWS)
        intervals = [estimate(pairs.loc[("event", TRI, m, site, "xyz_nll")]) for m in SINGLE_VIEWS]
        lines.append(f"| {site} | {xz.xyz_nll:.3f} | {yz.xyz_nll:.3f} | " + " | ".join(intervals) + " |")
    for ref in SINGLE_VIEWS:
        rows = contrast_rows(pairs, ref).xs("xyz_nll", level="metric")
        decisions = [f"{'、'.join(faces)}{kind}" for kind, faces in supported(rows).items() if faces]
        lines.append(f"\n三视图相对{SINGLE_VIEWS[ref]}的XYZ评分，" + "，".join(decisions) + "。")
    lines.extend(["", "体积预算下的命中率和每震NLL反映不同的使用目标。宜汇报两项评分及各面配对区间。"
                  "本组评估使用已监测到的目标面历史记录预测后续日期，适用范围为开采后滚动预测。",
                  "", "[逐面统计](summary.csv) · [14日成块配对区间](paired_14d.csv) · [日期和同震核查](support_audit.csv) · "
                  "[四面三视图定位与覆盖图](四面三视图定位与体积覆盖.png)", ""])
    (assessment / "论文结果段落与表格.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assessment", type=Path, default=HERE / "assessment")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    summary, pairs = read_tables(args.assessment)
    draw_figure(summary, pairs, args.assessment, args.pdf)
    write_results(summary, pairs, args.assessment)
    print(f"Wrote four-face figure and thesis tables to {args.assessment}", flush=True)


if __name__ == "__main__":
    main()
