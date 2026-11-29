"""Audit the recorded history clusters and refitted tracks in TX, TY and TZ."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from geometry_features import _trajectories
from plot_geometry_extraction import BANDWIDTH, INK, MUTED
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site


REVIEW = HERE / "results_geometry_review"
OUTPUT = REVIEW / "geometry_recheck"
PALETTE = ("#036893", "#A64918", "#7351A3", "#168265", "#9C3D76", "#4F6527")
OTHER = "#8B9DA8"


def load_case(site, row):
    times = site.events.time.to_numpy()
    first, cutoff = np.searchsorted(times, (row.day - 9, row.day))
    prior = site.events.iloc[first:cutoff]
    points = prior[["x", "y", "z"]].to_numpy(dtype=float)
    ages = row.day - prior.day.to_numpy()
    relative_time = prior.time.to_numpy() - row.day
    assert np.all((-9 <= relative_time) & (relative_time < 0))
    fits = []
    tracks = _trajectories(points, ages, BANDWIDTH, audit=fits)
    assert (len(points), len(tracks), sum(fit.moving for fit in fits)) == (
        row.history_events, row.tracks, row.moving_tracks)
    assigned = np.zeros(len(points), dtype=bool)
    for track, fit in zip(tracks, fits, strict=True):
        indices = fit.support_indices
        assert not assigned[indices].any()
        assigned[indices] = True
        medians = np.stack([np.median(points[indices][ages[indices] == age], axis=0) for age in fit.ages])
        np.testing.assert_array_equal(medians, fit.observed)
        if not fit.moving:
            np.testing.assert_array_equal(np.median(fit.observed, axis=0), track.center)
    return points, relative_time, tracks, fits, assigned


def draw_track(axis, dim, fit, track, color):
    order = np.argsort(-fit.ages)
    fit_time = -fit.ages[order]
    observed = fit.observed[order, dim]
    axis.scatter(fit_time, observed, s=37, facecolors="white", edgecolors=color,
                 linewidths=1.35, zorder=7)
    if fit.moving:
        fitted = fit.fitted[order, dim]
        endpoint = -fit.forecast_age
        axis.plot(fit_time, fitted, color=color, lw=2.2, solid_capstyle="round", zorder=5)
        axis.plot([fit_time[-1], endpoint], [fitted[-1], track.center[dim]],
                  color=color, lw=1.9, ls=(0, (4, 3)), zorder=6)
        axis.scatter(endpoint, track.center[dim], s=51, color=color, marker="D",
                     edgecolors="white", linewidths=.7, zorder=8, clip_on=False)
    else:
        axis.hlines(track.center[dim], fit_time[0], fit_time[-1], color=color, lw=1.8,
                    ls=(0, (1.3, 2.0)), zorder=5)
        axis.scatter(0, track.center[dim], s=61, facecolors="white", edgecolors=color, marker="s",
                     linewidths=1.6, zorder=8, clip_on=False)


def draw_dimension(axis, dim, row, case):
    points, relative_time, tracks, fits, assigned = case
    axis.set_facecolor("#F8FBFE")
    label = "XYZ"[dim]
    axis.text(.025, .95, f"T{label}", transform=axis.transAxes, color=INK, fontsize=12,
              fontweight="bold", va="top", bbox={"fc": "white", "ec": "none", "pad": 2}, zorder=12)
    low, high = np.percentile(points[:, dim], (2, 98))
    extrema = [low, high]
    for track, fit in zip(tracks, fits, strict=True):
        extrema.extend(points[fit.support_indices, dim])
        extrema.append(track.center[dim])
        if fit.moving:
            extrema.extend(fit.fitted[:, dim])
    low, high = np.min(extrema), np.max(extrema)
    pad = max(4., .13 * (high - low))
    axis.set_ylim(low - pad, high + pad)
    axis.set_xlim(-9.16, .32)
    ticks = np.arange(-9, 1)
    labels = pd.to_datetime(row.day + ticks, unit="D").strftime("%m/%d").tolist()
    axis.set_xticks(ticks, labels)
    axis.set_ylabel(f"{label}（m）", color=MUTED, fontsize=10, labelpad=6)
    axis.yaxis.set_major_locator(MaxNLocator(5))
    axis.grid(color="#E0E8EF", linewidth=.8, zorder=0)
    axis.axvline(0, color="#49677D", ls=(0, (4, 3)), lw=1.1, zorder=2)
    axis.tick_params(axis="both", colors=MUTED, labelsize=8.5, length=0, pad=5)
    axis.get_xticklabels()[-1].set_color(INK)
    axis.get_xticklabels()[-1].set_fontweight("bold")
    for side in axis.spines.values():
        side.set_color("#D8E4ED")
    axis.scatter(relative_time[~assigned], points[~assigned, dim], s=11, linewidths=0,
                 color=OTHER, alpha=.37, zorder=3, rasterized=True)
    for j, (track, fit) in enumerate(zip(tracks, fits, strict=True)):
        color = PALETTE[j % len(PALETTE)]
        support = fit.support_indices
        axis.scatter(relative_time[support], points[support, dim], s=13, linewidths=0,
                     color=color, alpha=.48, zorder=4, rasterized=True)
        draw_track(axis, dim, fit, track, color)


def mark_1208_step(axis, fits):
    fit = next(fit for fit in fits if fit.moving)
    by_age = dict(zip(fit.ages, fit.observed[:, 2], strict=True))
    before, after = by_age[7], by_age[6]
    accent = "#9C392C"
    axis.axvspan(-7, -6, color="#F9E5DF", alpha=.68, zorder=1)
    axis.annotate("", xy=(-6.48, after), xytext=(-6.48, before), zorder=8,
                  arrowprops={"arrowstyle": "<->", "color": accent, "lw": 1.15, "shrinkA": 0, "shrinkB": 0})
    axis.annotate(f"05/06 → 05/07\n日中位高程 +{after - before:.1f} m", xy=(-6.45, (before + after) / 2),
                  xytext=(.40, .45), textcoords="axes fraction", va="center", fontsize=9.4,
                  color=accent, zorder=10, bbox={"fc": "white", "ec": "none", "pad": 3, "alpha": .93},
                  arrowprops={"arrowstyle": "-", "color": accent, "lw": .9})


def plot_site(site, rows, output):
    fig, grid = plt.subplots(2, 3, figsize=(14.6, 8.8), facecolor="white")
    fig.subplots_adjust(left=.077, right=.966, top=.746, bottom=.153, hspace=.56, wspace=.24)
    fig.text(.077, .947, f"{site.name} 工作面 · 震源簇的时间轨迹", fontsize=24,
             color=INK, fontweight="bold")
    fig.text(.077, .905, "按时间分别看 X、Y、Z 坐标。两次起报沿用原复核图日期。", fontsize=11.5, color=MUTED)
    color = PALETTE[0]
    legend = [Line2D([], [], color=OTHER, marker="o", ls="", label="其他历史震源"),
              Line2D([], [], color=color, marker="o", ls="", label="簇内历史震源"),
              Line2D([], [], color=color, marker="o", markerfacecolor="white", ls="", label="每日簇中位点"),
              Line2D([], [], color=color, lw=2.0, label="历史拟合段"),
              Line2D([], [], color=color, marker="D", ls="--", label="外推与终点"),
              Line2D([], [], color=color, marker="s", markerfacecolor="white", ls=":", label="静态中心")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.07, .879), ncol=6, fontsize=10.2,
               frameon=False, columnspacing=1.6, handletextpad=.6)
    rows = rows.sort_values(["moving_tracks", "day"], ascending=[False, True])
    for row, axes in zip(rows.itertuples(index=False), grid, strict=True):
        case = load_case(site, row)
        fits = case[3]
        for dim, axis in enumerate(axes):
            draw_dimension(axis, dim, row, case)
        if site.name == "1208" and row.date == "2023-05-13":
            mark_1208_step(axes[2], fits)
        y = axes[0].get_position().y1 + .023
        fig.text(.077, y, f"{row.date} 00:00 · {len(fits)} 簇，{row.moving_tracks} 簇通过运动筛选",
                 fontsize=13.2, color=INK, fontweight="bold")
        for j, fit in enumerate(fits):
            x = .963 - .112 * (len(fits) - j - 1)
            fig.text(x, y + .001, f"● C{j + 1}  {len(fit.support_indices)} 件", ha="right",
                     fontsize=10.3, color=PALETTE[j % len(PALETTE)])
    fig.text(.077, .089, "细点按实际时刻绘制，日中位点放在当日 00:00。最右侧竖虚线为起报，空心方块标示静态中心在各坐标轴的值。",
             fontsize=9.7, color=MUTED)
    fig.text(.077, .058, "簇编号各日期独立。灰点显示范围按各轴 2%–98% 分位数聚焦，全部簇内支持点均纳入视窗。",
             fontsize=9.7, color=MUTED)
    fig.savefig(output / f"{site.name}_轨迹_TX_TY_TZ.png", dpi=205, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    preferred = [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts]
    plt.rcParams.update({"font.family": [*preferred, "DejaVu Sans"], "axes.unicode_minus": False})
    audited = pd.read_csv(REVIEW / "四面几何提取逐日诊断.csv", dtype={"site": str})
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.only or THRESHOLDS:
        rows = audited.loc[audited.site.eq(name) & audited.plotted]
        plot_site(load_site(name, THRESHOLDS[name], zhaolou_local=True), rows, args.output)


if __name__ == "__main__":
    main()
