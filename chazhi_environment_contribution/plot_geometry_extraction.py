"""Visual audit of the exact geometry channels used by the forecast model."""

from argparse import ArgumentParser

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from fields import Fields
from geometry_features import _plane_patches, _trajectories, geometry_features
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site


OUTPUT = HERE / "results_geometry_review"
BANDWIDTH = 60.
INK, MUTED = "#172B3D", "#4C6477"
MOTION, STATIC, PLANE, TARGET = "#176AA6", "#805616", "#6656A8", "#BF483C"
HISTORY_CMAP = LinearSegmentedColormap.from_list("history_age", ["#1C7D83", "#B3C6C8"])
TRACK_CMAP = LinearSegmentedColormap.from_list("track_heat", ["#F7FBFD", "#A3D0E5", "#287CAE", "#173E68"])
PLANE_CMAP = LinearSegmentedColormap.from_list("patch_heat", ["#FBF9FD", "#CBBCE4", "#7964B2", "#432879"])


def history_and_targets(field, day):
    past, _, target = field.rows(day)
    observed = field.points[past]
    ages = day - field.day[past]
    assert not len(ages) or ages.min() >= 1
    target_ids = field.voxels[target][field.is_high[target]]
    target_xyz = field.points[target][field.is_high[target]]
    return observed, ages, target_xyz, target_ids


def split_plane_matches(points, ages):
    early = _plane_patches(points[ages >= 5], ages[ages >= 5], BANDWIDTH)
    late = _plane_patches(points[ages < 5], ages[ages < 5], BANDWIDTH)
    if not early or not late:
        return len(early), len(late), 0
    centers = np.array([p.center for p in early])
    orientations = np.array([p.basis[:, 0] for p in early])
    tree = cKDTree(centers)
    matches = 0
    for patch in late:
        local = tree.query_ball_point(patch.center, 60.)
        if local and np.any(np.abs(orientations[local] @ patch.basis[:, 0]) >= np.cos(np.deg2rad(25.))):
            matches += 1
    return len(early), len(late), matches


def audit_site(field):
    diagnostics = []
    score_days = field.site.days.query("split == 'evaluation' and n_cd > 0")
    for row in score_days.itertuples(index=False):
        points, ages, xyz, ids = history_and_targets(field, row.day)
        assert len(ids) == row.n_cd
        fit = {}
        features = geometry_features(points, ages, field.grid.query[ids], trajectory_days=9, surface_days=9, audit=fit)
        early, late, matched = split_plane_matches(points, ages)
        diagnostics.append({"site": field.site.name, "threshold_j": field.site.threshold_j, "date": row.date,
                            "day": row.day, "history_events": len(points), "target_events": len(xyz),
                            "tracks": len(fit["tracks"]), "moving_tracks": sum(t.moving for t in fit["track_fits"]),
                            "patches": len(fit["patches"]), "track_support_at_targets": int((features["trajectory"] > 0).sum()),
                            "plane_support_at_targets": int((features["surface"] > 0).sum()),
                            "first_five_day_patches": early, "last_four_day_patches": late,
                            "last_four_day_patches_matched": matched})
    return pd.DataFrame(diagnostics)


def choose_cases(rows):
    midpoint = rows.day.median()
    dates = []
    for title, mask in (("通过运动筛选", rows.moving_tracks.gt(0)),
                        ("仅静态簇中心", rows.tracks.gt(0) & rows.moving_tracks.eq(0))):
        choices = rows[mask & rows.patches.gt(0)]
        if choices.empty:
            raise ValueError(f"No representative {title} day")
        nearest = (choices.day - midpoint).abs().sort_values(kind="stable").index[0]
        dates.append((title, rows.loc[nearest]))
    return dates


def viewport(points, bounds):
    low, high = np.quantile(points, [.015, .985], axis=0)
    center = (low + high) / 2
    half = np.maximum(.61 * (high - low), [96., 96., 36.])
    ranges = np.asarray(bounds, dtype=float)
    return np.column_stack([np.maximum(ranges[:, 0], center - half), np.minimum(ranges[:, 1], center + half)])


def axis_limits(axis, dims, extent):
    axis.set_facecolor("#FAFCFE")
    axis.set_xlim(*extent[dims[0]])
    axis.set_ylim(*extent[dims[1]])
    axis.set_xlabel("X（m）", color=MUTED, fontsize=9, labelpad=3)
    axis.set_ylabel(f"{'XYZ'[dims[1]]}（m）", color=MUTED, fontsize=9, labelpad=3)
    if dims == (0, 1):
        axis.set_aspect("equal", adjustable="box")
    axis.tick_params(axis="both", labelsize=8, length=0, colors=MUTED, pad=3)
    for spine in axis.spines.values():
        spine.set_color("#D8E4ED")


def points_panel(axis, points, ages, dims):
    axis.scatter(points[:, dims[0]], points[:, dims[1]], s=12, c=ages, cmap=HISTORY_CMAP,
                 norm=Normalize(1, 9), edgecolors="none", alpha=.82, linewidths=0, zorder=2)


def targets_panel(axis, points, dims):
    axis.scatter(points[:, dims[0]], points[:, dims[1]], marker="o", facecolors="none", edgecolors=TARGET,
                 s=67, lw=1.35, zorder=9)


def front_panel(axis, front):
    if front is not None:
        line = front.reshape(2, 2)
        axis.plot(line[:, 0], line[:, 1], lw=1.15, ls=(0, (4, 2)), color="#718090", zorder=4)


def draw_tracks(axis, tracks, details):
    for track, fit in zip(tracks, details, strict=True):
        if not fit.moving:
            axis.scatter(*track.center[:2], marker="s", color=STATIC, facecolors="white", s=37, linewidth=1.35, zorder=7)
            continue
        axis.plot(fit.observed[:, 0], fit.observed[:, 1], color=MOTION, alpha=.55, lw=1.0, zorder=5)
        axis.scatter(fit.observed[:, 0], fit.observed[:, 1], s=20, color=MOTION, alpha=.67, zorder=5)
        axis.plot(fit.fitted[:, 0], fit.fitted[:, 1], color=MOTION, lw=2., zorder=6)
        axis.annotate("", xy=track.center[:2], xytext=fit.fitted[0, :2],
                      arrowprops={"arrowstyle": "->", "color": MOTION, "lw": 1.55}, zorder=8)
        axis.scatter(*track.center[:2], color=MOTION, marker="D", s=25, zorder=8)


def draw_patches(axis, patches):
    phi = np.linspace(0, 2 * np.pi, 90, endpoint=True)
    circle = np.column_stack([np.cos(phi), np.sin(phi)])
    shown = sorted(patches, key=lambda p: p.strength, reverse=True)[:8]
    for patch in reversed(shown):
        xyz = patch.center + (circle * patch.scales[1:]) @ patch.basis[:, 1:].T
        axis.fill(xyz[:, 0], xyz[:, 2], facecolor=PLANE, alpha=.07, zorder=3)
        axis.plot(xyz[:, 0], xyz[:, 2], color=PLANE, alpha=.71, lw=1.25, zorder=4)
        axis.scatter(patch.center[0], patch.center[2], s=12, color=PLANE, zorder=5)


def compare_panels(fig, axes, field, title, row):
    observed, ages, target_xyz, target_ids = history_and_targets(field, int(row.day))
    fit = {}
    geometry = geometry_features(observed, ages, field.grid.query, trajectory_days=9, surface_days=9, audit=fit)
    cached = field.build(int(row.day))
    np.testing.assert_array_equal(target_ids, cached.targets)
    for name, group in (("trajectory", "trajectory"), ("surface", "surface")):
        np.testing.assert_array_equal(geometry[name], cached.features[:, field.col_groups[group][0]])
    extent = viewport(observed, field.site.bounds)
    outside = np.any((target_xyz[:, :2] < extent[:2, 0]) | (target_xyz[:, :2] > extent[:2, 1]), axis=1).sum()
    front, front_day = field.front(int(row.day))
    line_note = f"原前缘 {int(row.day - front_day)} 天前" if front_day is not None else "前缘缺测"
    box = axes[0].get_position()
    fig.text(box.x0, box.y1 + .036, f"{row.date} 00:00 起报  ·  {title}", fontsize=14, fontweight="bold", color=INK)
    fig.text(box.x0, box.y1 + .019, f"历史 {len(observed)} 件  ·  运动 {int(row.moving_tracks)}/{int(row.tracks)} 簇  ·  局部面片 {int(row.patches)} 个  ·  达标事件 {len(target_xyz)} 件  ·  XY 视窗外 {outside} 件  ·  {line_note}",
             fontsize=9.7, color=MUTED)

    headings = ("历史点及轨迹 · XY", "历史点及局部面片 · XZ", "实际入模：轨迹分数 · XY", "实际入模：面状分数 · XY")
    for axis, heading in zip(axes, headings, strict=True):
        axis.text(.02, .978, heading, transform=axis.transAxes, color=INK, va="top", fontsize=10.25,
                  fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0, "alpha": .94}, zorder=12)
    axis_limits(axes[0], (0, 1), extent)
    points_panel(axes[0], observed, ages, (0, 1))
    front_panel(axes[0], front)
    draw_tracks(axes[0], fit["tracks"], fit["track_fits"])
    targets_panel(axes[0], target_xyz, (0, 1))

    axis_limits(axes[1], (0, 2), extent)
    points_panel(axes[1], observed, ages, (0, 2))
    draw_patches(axes[1], fit["patches"])
    targets_panel(axes[1], target_xyz, (0, 2))

    for axis, name, cmap in zip(axes[2:], ("trajectory", "surface"), (TRACK_CMAP, PLANE_CMAP), strict=True):
        axis_limits(axis, (0, 1), extent)
        xy = geometry[name].reshape(field.grid.shape).max(axis=2).T
        axis.pcolormesh(*field.grid.edges[:2], xy, cmap=cmap, norm=PowerNorm(.65, vmin=0, vmax=1), shading="flat", zorder=1)
        front_panel(axis, front)
        targets_panel(axis, target_xyz, (0, 1))


def plot_site(field, rows):
    fig, grid = plt.subplots(2, 4, figsize=(16.4, 9.9), facecolor="white")
    fig.subplots_adjust(left=.069, right=.973, top=.767, bottom=.218, hspace=.54, wspace=.26)
    name = field.site.name
    fig.text(.069, .950, f"{name} 工作面 · 线与面特征提取复核", fontsize=24, fontweight="bold", color=INK)
    fig.text(.070, .911, f"目标能量 ≥{field.site.threshold_j:,.0f} J  |  起报前九天拟合  |  两个日期按留后日历中位点及运动状态选取", fontsize=12, color=MUTED)
    for axes, (title, row) in zip(grid, choose_cases(rows), strict=True):
        compare_panels(fig, axes, field, title, row)

    legend = [Line2D([0], [0], marker="o", ls="", color="#40969A", label="历史震源"),
              Line2D([0], [0], marker="D", color=MOTION, label="拟合线与外推中心"),
              Line2D([0], [0], marker="s", markerfacecolor="white", ls="", color=STATIC, label="静态中心"),
              Patch(facecolor="#F1E9FC", edgecolor=PLANE, label="局部 PCA 面片"),
              Line2D([0], [0], color="#718090", ls="--", label="起报前可用的工作面线"),
              Line2D([0], [0], marker="o", markerfacecolor="none", ls="", color=TARGET, label="目标日达标震源（评分核对）")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.065, .878), frameon=False, ncol=6, fontsize=10.1,
               handletextpad=.55, columnspacing=1.25)
    scales = ((.070, HISTORY_CMAP, Normalize(1, 9), [1, 5, 9], "历史震源距起报天数"),
              (.377, TRACK_CMAP, PowerNorm(.65, vmin=0, vmax=1), [0, .5, 1], "轨迹分数"),
              (.681, PLANE_CMAP, PowerNorm(.65, vmin=0, vmax=1), [0, .5, 1], "面状分数"))
    for x, cmap, norm, ticks, label in scales:
        bar = fig.add_axes([x, .146, .243, .012])
        cb = fig.colorbar(ScalarMappable(norm, cmap), cax=bar, orientation="horizontal", ticks=ticks)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=8.5, colors=MUTED)
        fig.text(x, .164, label, fontsize=10, color=MUTED)
    fig.text(.070, .082, "工作面米制坐标按历史范围放大。XY 等比例。XZ 按各轴范围显示得分最高的至多 8 个局部面片中央椭圆。热图为沿 Z 取最大值。", fontsize=10, color=MUTED)
    fig.text(.070, .052, "各图色条固定。前缘采用 D−2 或更早的可用记录。红圈只用于事后核对，拟合、外推和视窗均使用起报前的历史。", fontsize=10, color=MUTED)
    fig.savefig(OUTPUT / f"{name}_线与面提取效果.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    args = parser.parse_args()
    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "axes.unicode_minus": False})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    diagnostics = []
    for name in args.only or THRESHOLDS:
        field = Fields(load_site(name, THRESHOLDS[name], zhaolou_local=True))
        rows = audit_site(field)
        rows["plotted"] = rows.date.isin([case.date for _, case in choose_cases(rows)])
        plot_site(field, rows)
        diagnostics.append(rows)
        print(name, "extraction image and target support verified", flush=True)
    if not args.only:
        pd.concat(diagnostics, ignore_index=True).to_csv(OUTPUT / "四面几何提取逐日诊断.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
