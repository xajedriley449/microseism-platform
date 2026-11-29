"""Render archived cold-start cases and the calendar-time face trajectories."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext
import numpy as np

from summarize_cold_start import case_regions, read_case


LABELS = {"static_layout": "静态布局", "plan_nominal": "名义计划", "plan_mix": "混合计划",
          "observed_front": "实绩推进线", "observed_engineering": "实绩工程条件"}
CASE_ARMS = ("static_layout", "plan_nominal", "plan_mix", "observed_engineering")
SCENARIOS = ("plan_slow", "plan_nominal", "plan_fast", "plan_stop")


def configure_font():
    font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "axes.unicode_minus": False, "savefig.facecolor": "white"})


def draw_segment(axis, segments, color, linestyle):
    segments = np.asarray(segments, dtype=float)
    if segments.size == 0:
        return
    if segments.ndim == 2 and segments.shape[1] == 4:
        segments = segments.reshape(len(segments), 2, 2)
    if segments.ndim == 2 and segments.shape[1] == 2:
        segments = segments[None]
    if segments.ndim != 3 or segments.shape[-1] != 2:
        raise ValueError(f"Expected XY segment coordinates, got {segments.shape}")
    for segment in segments:
        if np.isfinite(segment).all():
            axis.plot(segment[:, 0], segment[:, 1], color=color, linestyle=linestyle, linewidth=1.2, alpha=.9)


def plot_cases(fold, output):
    paths = sorted((fold.folder / "cases").glob("*.npz"))
    if not paths:
        return
    positions = sorted({0, len(paths) // 2, len(paths) - 1})
    cases = [read_case(paths[index]) for index in positions]
    arms = [name for name in CASE_ARMS if any(name in entry[4] for entry in cases)]
    if not arms:
        return
    peak = max(mass.max() for entry in cases for name, mass in entry[4].items() if name in arms)
    norm = LogNorm(vmin=peak / 240, vmax=peak)
    figure = plt.figure(figsize=(3.65 * len(arms) + .9, 2.3 * len(cases) + 1.3), layout="constrained")
    grid = figure.add_gridspec(len(cases) + 1, len(arms) + 1,
                             width_ratios=([1] * len(arms)) + [.04], height_ratios=([1] * len(cases)) + [.14])
    mode_label = "严格前向" if fold.mode == "strict_forward" else "整面留出"
    threshold = f"≥{fold.threshold_j / 1000:g} kJ"
    figure.suptitle(f"{fold.face} 工作面  |  {mode_label}  |  计划与实绩位置场（{threshold}）", fontsize=16, x=.04, ha="left")
    panel = None
    for row, (date, x, y, marks, fields, segments, actual) in enumerate(cases):
        area = np.outer(np.diff(x), np.diff(y))
        for column, name in enumerate(arms):
            axis = figure.add_subplot(grid[row, column])
            if name not in fields:
                axis.text(.5, .5, "缺少配对工程条件", transform=axis.transAxes, ha="center", va="center", fontsize=9)
                axis.set_axis_off()
                continue
            panel = axis.pcolormesh(x, y, fields[name].T, shading="flat", norm=norm, cmap="magma", rasterized=True)
            density, _, levels = case_regions(fields[name], area, [.8])
            if min(area.shape) >= 2 and density.min() < levels[0] < density.max():
                axis.contour((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, density.T,
                             levels=levels, colors=["#bdeca7"], linewidths=.7, alpha=.8)
            if name in segments and not name.startswith("observed"):
                draw_segment(axis, segments[name], "#8ce1e7", "-")
            draw_segment(axis, actual, "#dce4ec", "--")
            axis.scatter(marks[:, 0], marks[:, 1], s=25, facecolors="none", edgecolors="#99faf2", linewidth=1.3)
            axis.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal")
            axis.tick_params(labelsize=8, length=2)
            if row == 0:
                axis.set_title(LABELS[name], fontsize=10, loc="left")
            if row == len(cases) - 1:
                axis.set_xlabel("局部 X（m）", fontsize=8)
            if column == 0:
                axis.set_ylabel(f"{date}\n局部 Y（m）", fontsize=9)
    if panel is None:
        plt.close(figure)
        return
    bar = figure.colorbar(panel, cax=figure.add_subplot(grid[:len(cases), len(arms)]), extend="min",
                          format=LogFormatterMathtext())
    bar.set_label("已发生目标事件时的网格位置概率", fontsize=9)
    bar.ax.tick_params(labelsize=7)
    legend_axis = figure.add_subplot(grid[len(cases), :])
    legend_axis.set_axis_off()
    legend_axis.legend(handles=[
        Line2D([0], [0], color="#3b838a", linestyle="-", label="计划推进线"),
        Line2D([0], [0], color="#738396", linestyle="--", label="实绩推进线（可核实时）"),
        Line2D([0], [0], color="#8bbd78", linestyle="-", label="80% 位置概率范围"),
        Line2D([0], [0], linestyle="none", marker="o", markerfacecolor="none", markeredgecolor="#218c83",
               label="实测目标事件，仅用于评分"),
    ], frameon=False, loc="center", ncol=4, fontsize=9)
    figure.savefig(output / f"cases_{fold.mode}_{fold.face}.png", dpi=155)
    plt.close(figure)


def plot_trajectory(folds, calendars, output, *, occurrence=False):
    columns = min(2, len(folds))
    rows = (len(folds) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(11.2, rows * 3.0), squeeze=False, layout="constrained")
    title = "全工作面目标事件日概率  |  计划情景与实测时点" if occurrence else "冻结计划与实际推进位置  |  各面独立使用局部米制网格"
    measure = "prob_any_cd" if occurrence else "planned_front_x_m"
    observed_title = "合格评价日实测非零" if occurrence else "可核实实绩"
    axis_label = "当日目标事件至少一次的概率" if occurrence else "局部推进 X（m）"
    figure.suptitle(title, fontsize=15, x=.04, ha="left")
    for axis, fold, nominal in zip(axes.flat, folds, calendars):
        if measure not in fold.forecast:
            axis.set_axis_off()
            continue
        plans = fold.forecast.loc[fold.forecast.model.isin(SCENARIOS)].pivot(index="date", columns="model", values=measure)
        plans = plans.reindex(nominal.date)
        x = nominal.lead_day.to_numpy()
        lower, upper = plans.min(axis=1).to_numpy(), plans.max(axis=1).to_numpy()
        axis.fill_between(x, lower, upper, color="#d5e8e8", linewidth=0)
        axis.plot(x, nominal[measure], color="#146476", linewidth=1.6)
        if occurrence:
            available = (fold.daily.model.eq("plan_nominal") & fold.daily.cohort.eq("all_eligible") & fold.daily.events.gt(0))
            positive = nominal.date.isin(fold.daily.loc[available, "date"])
            axis.scatter(x[positive], np.full(positive.sum(), .97), color="#a45330", marker="|", s=21, alpha=.7)
            axis.set_ylim(0, 1)
        elif "actual_front_x_m" in nominal:
            known = nominal.actual_front_x_m.notna()
            axis.scatter(x[known], nominal.loc[known, "actual_front_x_m"], color="#a45330", s=5, alpha=.7, linewidths=0)
        mode = "严格前向" if fold.mode == "strict_forward" else "整面留出"
        threshold = f"  |  ≥{fold.threshold_j / 1000:g} kJ" if occurrence else ""
        axis.set_title(f"{fold.face}  |  {mode}{threshold}", loc="left", fontsize=11)
        axis.set_xlabel("计划起点后的天数", fontsize=8)
        axis.set_ylabel(axis_label, fontsize=8)
        axis.tick_params(labelsize=8, length=2)
        axis.grid(axis="y", color="#e7ebee", linewidth=.7)
        axis.set_axisbelow(True)
        for name in ("top", "right"):
            axis.spines[name].set_visible(False)
    for axis in list(axes.flat)[len(folds):]:
        axis.set_axis_off()
    visible = axes[0, 0]
    visible.legend(handles=[Line2D([0], [0], color="#146476", label="名义计划"),
                            Line2D([0], [0], color="#d5e8e8", linewidth=7, label="计划情景范围"),
                            Line2D([0], [0], marker="|" if occurrence else "o", linestyle="none", markersize=4,
                                   color="#a45330", label=observed_title)],
                   loc="best", frameon=False, fontsize=8)
    file_name = "occurrence_trajectories.png" if occurrence else "advance_trajectories.png"
    figure.savefig(output / file_name, dpi=175)
    plt.close(figure)


def render(folds, nominal, output):
    configure_font()
    plot_trajectory(folds, nominal, output)
    plot_trajectory(folds, nominal, output, occurrence=True)
    for fold in folds:
        plot_cases(fold, output)
