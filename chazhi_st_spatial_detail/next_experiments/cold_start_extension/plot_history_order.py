"""Render paired H7 chronology, availability and held-out probability-cloud comparisons."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from verify_history_order import FOLD_NAMES, MAIN_ARMS, OUTAGE_ARMS, panel_mass


HERE = Path(__file__).resolve().parent
LABELS = {"engineering": "仅工程条件", "h7_summary": "两时间窗汇总", "h7_unordered": "等容量，无逐日顺序",
          "h7_ordered": "按逐日顺序", "h7_recent3_missing": "最近三天缺测", "h7_only_recent3": "仅最近三天可用"}
STATES = {"none": ("无可用 H7", "#c5cace"), "partial": ("H7 部分可用", "#c3864d"),
          "full": ("H7 七天全窗可用", "#318492")}


def configure_font():
    font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "axes.unicode_minus": False, "savefig.facecolor": "white"})


def display_label(protocol, target):
    return f"{target}　{'整面留出' if protocol == 'whole_face' else '档案日期前向'}"


def paired_plot(output):
    pairs = pd.read_csv(output / "history_paired_14d.csv", dtype={"site": str})
    full = pairs.query("cohort == 'h7_full' and comparison == 'h7_ordered'").copy()
    full["label"] = [display_label(mode, target) for mode, target in zip(full.protocol, full.site, strict=True)]
    layout = list(dict.fromkeys(full.label))
    if not layout:
        return
    metrics = (("mass_nll", "每震位置 NLL 差"), ("count_nll", "逐日次数 NLL 差"), ("count_brier", "当日至少一震 Brier 差"))
    controls = (("engineering", "逐日顺序 − 仅工程条件", "#147990", "o"),
                ("h7_unordered", "逐日顺序 − 等容量无序", "#b96130", "s"))
    figure, axes = plt.subplots(1, 3, figsize=(12.2, 5.1), sharey=True, layout="constrained")
    figure.suptitle("七天记录均可用时，逐日顺序提供的额外信息", fontsize=16, x=.04, ha="left")
    positions = pd.Series(np.arange(len(layout)), index=layout)
    for axis, (metric, title) in zip(axes, metrics, strict=True):
        axis.axvline(0, color="#999fa5", linewidth=.9, linestyle="--")
        for index, (reference, name, color, marker) in enumerate(controls):
            selected = full.loc[full.metric.eq(metric) & full.reference.eq(reference)]
            levels = positions.reindex(selected.label).to_numpy() + (index - .5) * .26
            left, right = selected.q025.to_numpy(), selected.q975.to_numpy()
            axis.hlines(levels, left, right, colors=color, linewidth=1.3)
            axis.scatter(selected.delta, levels, color=color, marker=marker, s=30, zorder=4, label=name)
        axis.set_xlabel(title + "（向左改善）", fontsize=9)
        axis.grid(axis="y", color="#e3e7e9", linewidth=.7)
        axis.tick_params(axis="both", labelsize=8, length=2)
        for name in ("top", "right"):
            axis.spines[name].set_visible(False)
    axes[0].set_yticks(positions, layout, fontsize=9)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower center", bbox_to_anchor=(.5, -0.30), ncol=2, frameon=False, fontsize=8)
    figure.savefig(output / "history_order_paired.png", dpi=175)
    plt.close(figure)


def coverage_plot(output):
    coverage = pd.read_csv(output / "history_availability.csv", dtype={"site": str})
    coverage = coverage.query("after_first_score == 'all'").copy()
    coverage["label"] = [display_label(mode, target) for mode, target in zip(coverage.protocol, coverage.site, strict=True)]
    support = coverage.pivot(index="label", columns="history_state", values="state_scoring_days")
    support = support.reindex(list(dict.fromkeys(coverage.label)))
    events = coverage.pivot(index="label", columns="history_state", values="threshold_events").reindex(support.index)
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), sharey=True, layout="constrained")
    figure.suptitle("真实可用的历史窗口与目标事件分母", fontsize=16, x=.04, ha="left")
    for axis, values, label in zip(axes, (support, events), ("评分日数", "达到各面能量阈值的事件数"), strict=True):
        baseline = np.zeros(len(values), dtype=float)
        for state, (text, color) in STATES.items():
            width = values[state].fillna(0).to_numpy()
            axis.barh(range(len(values)), width, left=baseline, color=color, height=.65, label=text)
            baseline += width
        axis.set_xlabel(label, fontsize=9)
        axis.tick_params(axis="both", labelsize=8, length=0)
        for name in ("top", "right", "left"):
            axis.spines[name].set_visible(False)
    axes[0].set_yticks(range(len(support)), support.index, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, -0.29), ncol=3, frameon=False, fontsize=9)
    figure.savefig(output / "h7_availability.png", dpi=175)
    plt.close(figure)


def pick_case_paths(folder):
    classified = {"none": [], "partial": [], "full": []}
    for path in sorted((folder / "cases").glob("*.npz")):
        with np.load(path, allow_pickle=False) as packet:
            known = packet["history_known_mask"]
        state = "full" if known.all() else "partial" if known.any() else "none"
        classified[state].append(path)
    return [group[len(group) // 2] for state in ("none", "partial", "full") if (group := classified[state])]


def case_metadata(path, arms, suffix):
    with np.load(path, allow_pickle=False) as packet:
        x, y = packet["x_edges"], packet["y_edges"]
        field_keys = [name for name in arms if name + suffix in packet]
        fields = {name: packet[name + suffix] for name in field_keys}
        points = next((packet[key] for key in ("observed_xy", "obs_xy", "target_xy") if key in packet), np.empty((0, 2)))
        front = packet["front_segments"] if "front_segments" in packet else np.empty((0, 2, 2))
        known = packet["history_known_mask"].sum(axis=0)
    shape = (len(x) - 1, len(y) - 1)
    for name, field in fields.items():
        if field.shape != shape:
            raise ValueError(f"{name} forecast does not match XY edge grid in {path}")
        if suffix == "_xy":
            np.testing.assert_allclose(field.sum(dtype=float), 1, rtol=0, atol=2e-5)
    return x, y, fields, np.asarray(points).reshape(-1, 2), front, known


def render_case_rows(folder, output, mode, target, paths, arms, suffix, kind):
    cases = [case_metadata(path, arms, suffix) for path in paths]
    arms = [arm for arm in arms if any(arm in case[2] for case in cases)]
    if not arms:
        return
    found = [mass for case in cases for mass in case[2].values()]
    peak = max(float(field.max()) for field in found)
    norm = LogNorm(vmin=peak / 160, vmax=peak)
    figure = plt.figure(figsize=(3.3 * len(arms) + .8, 2.2 * len(cases) + 1.15), layout="constrained")
    grid = figure.add_gridspec(len(cases) + 1, len(arms) + 1,
                             width_ratios=([1] * len(arms)) + [.043], height_ratios=([1] * len(cases)) + [.14])
    threshold = json.loads((folder / "fit.json").read_text(encoding="utf-8"))["threshold_j"]
    descriptor = "发生后的空间概率" if suffix == "_xy" else "各格当日至少一次的概率"
    figure.suptitle(f"{display_label(mode, target)}  |  {descriptor}（≥{threshold / 1000:g} kJ）", fontsize=15,
                    x=.04, ha="left")
    panel = None
    for row, (path, case) in enumerate(zip(paths, cases, strict=True)):
        x, y, fields, points, front, known = case
        for column, arm in enumerate(arms):
            axis = figure.add_subplot(grid[row, column])
            if arm not in fields:
                axis.set_axis_off()
                continue
            panel = axis.pcolormesh(x, y, fields[arm].T, shading="flat", norm=norm, cmap="magma", rasterized=True)
            for segment in np.asarray(front).reshape(-1, 2, 2):
                axis.plot(segment[:, 0], segment[:, 1], color="#c7d7e7", linewidth=1, linestyle="--")
            axis.scatter(points[:, 0], points[:, 1], s=24, facecolors="none", edgecolors="#73eae4", linewidth=1.15)
            axis.set(aspect="equal", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
            axis.tick_params(labelsize=8, length=2)
            if row == 0:
                axis.set_title(LABELS[arm], fontsize=10, loc="left")
            if row == len(cases) - 1:
                axis.set_xlabel("局部 X（m）", fontsize=8)
            if column == 0:
                axis.set_ylabel(f"{path.stem}\n低能 {known[0]}/7 · 高能 {known[1]}/7\n局部 Y（m）", fontsize=8)
    if panel is None:
        plt.close(figure)
        return
    color = figure.colorbar(panel, cax=figure.add_subplot(grid[:len(cases), len(arms)]), extend="min")
    color.set_label(descriptor, fontsize=9)
    color.ax.tick_params(labelsize=7)
    legend_axis = figure.add_subplot(grid[len(cases), :])
    legend_axis.set_axis_off()
    legend_axis.legend(handles=[Line2D([0], [0], color="#7791a5", linestyle="--", label="起报可用推进线"),
                                Line2D([0], [0], linestyle="none", marker="o", markerfacecolor="none",
                                       markeredgecolor="#238882", label="实测目标事件，仅用于评分")],
                       frameon=False, loc="center", ncol=2, fontsize=8)
    figure.savefig(output / f"{kind}_{mode}_{target}.png", dpi=155)
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "history_order")
    parser.add_argument("--assessment", type=Path)
    args = parser.parse_args()
    output = args.assessment or args.root / "assessment"
    configure_font()
    paired_plot(output)
    coverage_plot(output)
    for mode, names in FOLD_NAMES.items():
        for target in sorted(names):
            folder = args.root / mode / target
            paths = pick_case_paths(folder)
            if paths:
                render_case_rows(folder, output, mode, target, paths, MAIN_ARMS, "_xy", "location")
            if mode == "strict_forward" and target == "7304":
                complete = [path for path in paths if (case_metadata(path, OUTAGE_ARMS, "_xy")[2])]
                if complete:
                    arms = ("engineering", "h7_ordered", "h7_recent3_missing", "h7_only_recent3")
                    render_case_rows(folder, output, mode, target, complete, arms, "_prob_any_xy", "outage_occurrence")
    print(f"Saved rolling forecast maps and diagnostics in {output}")


if __name__ == "__main__":
    main()
