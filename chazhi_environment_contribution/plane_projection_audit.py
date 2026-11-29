"""Trace the points behind archived local PCA patches and render their three projections."""

from argparse import ArgumentParser
from dataclasses import dataclass
from math import ceil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from fields import Fields
from geometry_features import PlanePatch, _pca, _plane_patches
from plot_geometry_extraction import history_and_targets
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site


SOURCE = HERE / "results_geometry_review" / "四面几何提取逐日诊断.csv"
OUTPUT = SOURCE.parent / "geometry_recheck"
BANDWIDTH_M = 60.
GAP_M = 20.
GAP_SENSITIVITY_M = (15., GAP_M, 25., 30.)
INK, MUTED = "#193048", "#4C6477"
POINT, PLANE, FLAG = "#64838A", "#6250A3", "#C45036"
VIEWS = ((0, 1), (0, 2), (1, 2))


@dataclass(frozen=True)
class PatchAudit:
    number: int
    patch: PlanePatch
    support: np.ndarray
    component_labels: np.ndarray
    component_sizes: tuple[int, ...]
    separation_m: float
    support_threshold: int
    gap_axis: str
    gap_low_m: float
    gap_high_m: float

    @property
    def gap_m(self):
        return self.gap_high_m - self.gap_low_m

    @property
    def flagged(self):
        return self.gap_m >= GAP_M


@dataclass(frozen=True)
class Case:
    site: str
    date: str
    day: int
    points: np.ndarray
    ages: np.ndarray
    patches: tuple[PatchAudit, ...]


def initialize_fonts():
    available = {item.name for item in font_manager.fontManager.ttflist}
    fonts = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "axes.unicode_minus": False, "text.color": INK})


def support_split(points, min_support):
    """Find the widest empty elevation interval with substantial support on either side."""
    labels = np.zeros(len(points), dtype=int)
    if len(points) < 2 * min_support:
        return labels, (len(points),), np.nan, "", np.nan, np.nan

    ordered = np.sort(points[:, 2])
    jumps = np.diff(ordered)
    eligible = jumps[min_support - 1:len(points) - min_support]
    row = eligible.argmax() + min_support - 1
    low, high = ordered[row:row + 2]
    if low == high:
        return labels, (len(points),), np.nan, "", np.nan, np.nan
    labels[points[:, 2] >= high] = 1
    separation = cdist(points[labels == 0], points[labels == 1]).min()
    return labels, (row + 1, len(points) - row - 1), separation, "Z", low, high


def trace_patches(points, ages):
    support_indexes = []
    patches = _plane_patches(points, ages, BANDWIDTH_M, support_audit=support_indexes)
    strength_order = sorted(range(len(patches)), key=lambda index: patches[index].strength, reverse=True)
    audited = []
    for number, index in enumerate(strength_order, 1):
        support = support_indexes[index]
        patch = patches[index]
        np.testing.assert_allclose(patch.center, points[support].mean(axis=0), rtol=0., atol=1e-8)
        threshold = max(5, ceil(.15 * len(support)))
        labels, sizes, separation, axis, low, high = support_split(points[support], threshold)
        audited.append(PatchAudit(number, patch, support, labels, sizes, separation, threshold, axis, low, high))
    return tuple(audited)


def load_cases(site):
    table = pd.read_csv(SOURCE, dtype={"site": str})
    selected = table.loc[table.site.eq(site) & table.plotted].sort_values("date")
    assert len(selected) == 2
    field = Fields(load_site(site, THRESHOLDS[site], zhaolou_local=True))
    dates = []
    for row in selected.itertuples(index=False):
        points, ages, _, _ = history_and_targets(field, row.day)
        patches = trace_patches(points, ages)
        assert len(patches) == row.patches and len(points) == row.history_events
        dates.append(Case(site, row.date, row.day, points, ages, patches))
    return dates


def display_patches(case):
    original = case.patches[:8]
    more_flags = tuple(item for item in case.patches[8:] if item.flagged)[:2]
    return original + more_flags


def ellipse(patch):
    radians = np.linspace(0, 2 * np.pi, 100)
    circle = np.column_stack((np.cos(radians), np.sin(radians)))
    return patch.center + (circle * patch.scales[1:]) @ patch.basis[:, 1:].T


def xyz_extent(case):
    coords = np.vstack([case.points, *(ellipse(item.patch) for item in display_patches(case))])
    low, high = coords.min(axis=0), coords.max(axis=0)
    padding = np.maximum(.045 * (high - low), 5.)
    return np.column_stack((low - padding, high + padding))


def section_extent(case):
    local = np.vstack([np.quantile(case.points, [.015, .985], axis=0),
                       *(ellipse(item.patch) for item in display_patches(case)),
                       *(case.points[item.support] for item in display_patches(case))])
    low, high = local.min(axis=0), local.max(axis=0)
    pad = np.maximum(.08 * (high - low), 6.)
    return np.column_stack((low - pad, high + pad))


def plot_projection(axis, case, pair, shown, bounds):
    i, j = pair
    axis.set_title("XYZ"[i] + "XYZ"[j], loc="left", fontweight="bold", fontsize=13, pad=8)
    axis.scatter(case.points[:, i], case.points[:, j], s=9, color=POINT, linewidth=0, alpha=.62, zorder=2)
    labels = {item.number for item in shown[:8] if item.flagged}
    if not labels:
        labels = {1}
    for item in sorted(shown, key=lambda item: item.flagged):
        edge = ellipse(item.patch)
        color = FLAG if item.flagged else PLANE
        axis.fill(edge[:, i], edge[:, j], color=color, alpha=.055, linewidth=0, zorder=1)
        axis.plot(edge[:, i], edge[:, j], color=color, alpha=.85, linewidth=1.1,
                  linestyle="--" if item.flagged else "-", zorder=3 if item.flagged else 2.5)
        if item.number in labels:
            center = item.patch.center
            offset = {1: (4, 5), 3: (7, 18), 4: (-18, 6)}.get(item.number, (4, 5))
            axis.annotate(f"P{item.number}", (center[i], center[j]), xytext=offset,
                          textcoords="offset points", color=color, fontsize=7.2, fontweight="bold", zorder=4,
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": .65, "alpha": .85})
    axis.set(xlim=bounds[i], ylim=bounds[j], xlabel=f"{'XYZ'[i]}（m）", ylabel=f"{'XYZ'[j]}（m）")
    axis.set_aspect("equal", adjustable="box")
    axis.set_anchor("N")
    axis.set_facecolor("#F7FAFC")
    axis.tick_params(labelsize=8, colors=MUTED, length=2)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)
    for spine in axis.spines.values():
        spine.set_color("#D5E1E8")


def plot_projections(site, cases):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 9.0), facecolor="white")
    fig.subplots_adjust(left=.082, right=.96, top=.765, bottom=.159, hspace=.59, wspace=.34)
    fig.text(.080, .945, f"{site} 工作面  |  PCA 面片三视图", fontsize=23, fontweight="bold")
    fig.text(.081, .905, "用同一批面片互查 XY、XZ、YZ。三视图横纵轴均按米等比例绘制。", fontsize=11, color=MUTED)
    legend = [Line2D([], [], marker="o", ls="", color=POINT, label="起报前九天的历史震源", markersize=4),
              Line2D([], [], color=PLANE, label="原局部 PCA 面片"),
              Line2D([], [], color=FLAG, ls="--", label="支持点跨越空带的待复核面片")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.075, .881), ncol=3, frameon=False, fontsize=10)
    for index, (case, row) in enumerate(zip(cases, axes, strict=True)):
        shown = display_patches(case)
        bounds = section_extent(case)
        in_frame = ((case.points >= bounds[:, 0]) & (case.points <= bounds[:, 1])).all(axis=1)
        flags = sum(item.flagged for item in case.patches)
        row_top = .855 if index == 0 else .507
        fig.text(.081, row_top - .045, f"{case.date} 起报", fontsize=13, fontweight="bold")
        fig.text(.35, row_top - .045, f"历史 {len(case.points)} 件 · 局部窗外 {(~in_frame).sum()} 件 · 原面片 {len(case.patches)} 个 · 待复核 {flags} 个",
                 fontsize=10, color=MUTED)
        for axis, pair in zip(row, VIEWS, strict=True):
            plot_projection(axis, case, pair, shown, bounds)
    fig.text(.081, .089, "画原图得分前八的面片，另补最多两块待复核面片。编号 P1 起按原面片得分排序，三个投影和三维图使用相同编号。",
             fontsize=9.0, color=MUTED)
    fig.text(.081, .062, "红虚线保留原拟合形状供核对。支持点的 Z 向空带 ≥20 m、两侧各有至少 5 件且各占至少 15% 时标记。",
             fontsize=9.0, color=MUTED)
    fig.savefig(OUTPUT / f"{site}_面片_XY_XZ_YZ.png", dpi=200, facecolor="white")
    plt.close(fig)


def plot_bridges(case):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.4), facecolor="white")
    fig.subplots_adjust(left=.078, right=.96, top=.66, bottom=.20, wspace=.27)
    fig.text(.077, .925, "1208 工作面  |  跨越上下两团震源的 PCA 面片", fontsize=23, fontweight="bold")
    fig.text(.078, .854, f"{case.date} 00:00 起报 · 每格只突出该面片实际用于拟合的支持点", fontsize=11, color=MUTED)
    group_colors = ("#287A9E", "#41804E")
    legend = [Line2D([], [], marker="o", ls="", color=color, label=label, markersize=5)
              for color, label in zip(group_colors, ("低标高组支持点及拟合", "高标高组支持点及拟合"), strict=True)]
    legend.append(Line2D([], [], color=FLAG, ls="--", label="原跨层 PCA 面片"))
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.075, .823), ncol=3, frameon=False, fontsize=10)
    stats = []
    for axis, number in zip(axes, (1, 3, 4), strict=True):
        item = case.patches[number - 1]
        assert item.flagged
        points = case.points[item.support]
        original = ellipse(item.patch)
        bounds = [points, original]
        dips = []
        for side, color in enumerate(group_colors):
            members = item.component_labels == side
            group = points[members]
            center, values, basis = _pca(group)
            dip = np.rad2deg(np.arccos(np.clip(abs(basis[2, 0]), 0., 1.)))
            dips.append(dip)
            group_edge = ellipse(PlanePatch(center, basis, np.clip(2 * np.sqrt(values), 12., BANDWIDTH_M), 1.))
            bounds.append(group_edge)
            axis.scatter(group[:, 0], group[:, 2], color=color, s=19, alpha=.83, zorder=4)
            axis.plot(group_edge[:, 0], group_edge[:, 2], color=color, linewidth=1.65, zorder=3)
            stats.append({"patch_id": f"P{number}", "group": side + 1, "events": len(group),
                          "support_days": len(np.unique(case.ages[item.support[members]])), "dip_deg": dip,
                          "center_z_m": center[2], "original_dip_deg": np.rad2deg(np.arccos(np.clip(abs(item.patch.basis[2, 0]), 0., 1.)))})
        low, high = np.vstack(bounds).min(axis=0), np.vstack(bounds).max(axis=0)
        axis.set(xlim=(low[0] - 5, high[0] + 5), ylim=(low[2] - 4, high[2] + 4), xlabel="X（m）", ylabel="Z（m）")
        axis.axhspan(item.gap_low_m, item.gap_high_m, color="#F8F1E4", zorder=0)
        axis.plot(original[:, 0], original[:, 2], color=FLAG, linestyle="--", linewidth=1.75, zorder=2)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(f"P{number}  |  Z 空带 {item.gap_m:.1f} m", loc="left", fontsize=12, fontweight="bold", pad=17)
        axis.text(0, 1.013, f"下／上 {item.component_sizes[0]}／{item.component_sizes[1]} 件 · 分组倾角 {dips[0]:.1f}°／{dips[1]:.1f}°",
                  transform=axis.transAxes, fontsize=9.1, color=MUTED)
        axis.tick_params(colors=MUTED, length=2, labelsize=8.5)
        for spine in axis.spines.values():
            spine.set_color("#D5E1E8")
    fig.text(.078, .087, "淡黄色是该面片支持点的标高空带。分组后单独拟合只用于核对几何，也保留原面片轮廓供比较。", fontsize=9.5, color=MUTED)
    fig.savefig(OUTPUT / "1208_跨层面片支持点复核.png", dpi=200, facecolor="white")
    plt.close(fig)
    return pd.DataFrame(stats)


def export_cases(cases):
    patches, supporters, sensitivity = [], [], []
    for case in cases:
        shown = {item.number for item in display_patches(case)}
        for item in case.patches:
            patch = item.patch
            points = case.points[item.support]
            xyz = dict(zip(("center_x_m", "center_y_m", "center_z_m"), patch.center, strict=True))
            patches.append({"site": case.site, "date": case.date, "patch_id": f"P{item.number}", **xyz,
                            "strength": patch.strength, "support_events": len(item.support),
                            "component_sizes": "/".join(map(str, item.component_sizes)), "separation_m": item.separation_m,
                            "gap_axis": item.gap_axis, "gap_low_m": item.gap_low_m, "gap_high_m": item.gap_high_m, "gap_m": item.gap_m,
                            "support_threshold": item.support_threshold, "flagged": item.flagged, "shown": item.number in shown})
            for row, group, point in zip(item.support, item.component_labels, points, strict=True):
                supporters.append({"site": case.site, "date": case.date, "patch_id": f"P{item.number}",
                                   "history_row_zero_based": row, "days_before_issue": case.ages[row],
                                   "x_m": point[0], "y_m": point[1], "z_m": point[2], "component": group + 1})
            for gap in GAP_SENSITIVITY_M:
                sensitivity.append({"site": case.site, "date": case.date, "patch_id": f"P{item.number}", "threshold_m": gap,
                                    "largest_supported_gap_m": item.gap_m, "flagged": item.gap_m >= gap})
    return pd.DataFrame(patches), pd.DataFrame(supporters), pd.DataFrame(sensitivity)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    args = parser.parse_args()
    initialize_fonts()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for site in args.only or THRESHOLDS:
        site_cases = load_cases(site)
        plot_projections(site, site_cases)
        for suffix, table in zip(("面片核查", "面片支持点", "空带门槛敏感性"), export_cases(site_cases), strict=True):
            table.fillna("").to_csv(OUTPUT / f"{site}_{suffix}.csv", index=False, encoding="utf-8-sig")
        if site == "1208":
            example = next(case for case in site_cases if case.date == "2023-05-13")
            plot_bridges(example).to_csv(OUTPUT / "1208_跨层面片分组拟合.csv", index=False, encoding="utf-8-sig")
        print(site, [(case.date, len(case.patches), sum(item.flagged for item in case.patches)) for case in site_cases], flush=True)


if __name__ == "__main__":
    main()
