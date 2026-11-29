"""Plot matched per-face score differences for the engineering-only experiment."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
FACES = ("6306", "1208", "7303", "7304")
SHAPES = ("gaussian", "gaussian_nn", "direct_nn")
COUNT_MODELS = ("constant", "engineering_poisson", "direct_nn")
LABELS = {
    "gaussian": "高斯",
    "gaussian_nn": "高斯加神经修正",
    "direct_nn": "直接神经网络",
    "uniform": "按面积均匀",
    "constant": "训练面平均次数",
    "engineering_poisson": "采动泊松次数",
}
COLORS = {
    "gaussian": "#687784",
    "gaussian_nn": "#137d79",
    "direct_nn": "#bd5933",
    "uniform": "#858f55",
    "constant": "#687784",
    "engineering_poisson": "#137d79",
}
MARKERS = {"gaussian_nn": "D", "engineering_poisson": "D", "direct_nn": "o"}


def font():
    path = Path("C:/Windows/Fonts/msyh.ttc")
    if path.exists():
        font_manager.fontManager.addfont(path.as_posix())
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False


def read_summary(folder, cohort):
    summary = pd.read_csv(folder / "summary.csv", dtype={"site": str})
    chosen = summary.loc[summary.cohort.eq(cohort)].copy()
    if chosen.empty or chosen.duplicated(["site", "model"]).any():
        raise ValueError(f"{folder}: expected one row per face and model for {cohort}")
    return chosen.set_index(["site", "model"])


def point(axis, value, row, name):
    axis.scatter(value, row, marker=MARKERS.get(name, "s"), s=41, color=COLORS.get(name, "#455665"),
                 edgecolors="white", linewidths=.45, zorder=3)


def deltas(table, face, column, preferred, picks):
    if face not in table.index.get_level_values("site"):
        return {}
    fields = table.xs(face).loc[:, column].dropna()
    base = next((key for key in preferred if key in fields and np.isfinite(fields[key])), None)
    if base is None:
        return {}
    return {key: fields[key] - fields[base] for key in picks if key in fields and np.isfinite(fields[key])}


def capture(table, face):
    if face not in table.index.get_level_values("site"):
        return {}
    records = table.xs(face)
    return {arm: 100 * records.loc[arm, "hit_5"] / records.loc[arm, "events"]
            for arm in SHAPES if arm in records.index and records.loc[arm, "events"] > 0
            and np.isfinite(records.loc[arm, "hit_5"])}


def target_support(tables, face):
    for table in tables:
        if face in table.index.get_level_values("site"):
            rows = table.xs(face)
            if not rows.empty:
                record = rows.iloc[0]
                return int(record.test_days), int(record.events)
    return None, None


def draw_comparison(spatial, count, output):
    threshold = float(spatial.threshold_j.iloc[0])
    if spatial.threshold_j.nunique() != 1 or count.threshold_j.nunique() != 1 or count.threshold_j.iloc[0] != threshold:
        raise ValueError("One comparison figure requires a single common event-energy threshold")
    face_rows = [face for face in FACES if target_support((spatial, count), face)[0] is not None]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5), sharey=True, layout="constrained")
    fig.suptitle(f"四工作面轮流留出　|　能量 ≥ {threshold / 1000:g} kJ", x=.035, ha="left", fontsize=17)
    face_labels = [f"{face}　{target_support((spatial, count), face)[1]} 条事件" for face in face_rows]
    rows = np.arange(len(face_rows))
    axes[0].set_yticks(rows, face_labels)
    axes[0].set_ylim(len(rows) - .57, -.60)
    for axis, title in zip(axes, ("每震位置 NLL 差", "最高密度 5% 面积命中率", "每日次数 NLL 差"), strict=True):
        axis.set_title(title, loc="left", fontsize=12)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e6ebef", linewidth=.9)
        axis.tick_params(length=0, labelsize=9)
        for spine in axis.spines.values():
            spine.set_visible(False)
    for axis in (axes[0], axes[2]):
        axis.axvline(0, linewidth=.8, color="#aab8c1", zorder=1)
    axes[0].set_xlabel("相对高斯，< 0 为改善")
    axes[1].set_xlabel("同一面按相同面积预算评价（%）")
    count_baseline = "训练面均值" if "constant" in count.index.get_level_values("model") else "采动泊松基线"
    axes[2].set_xlabel(f"相对{count_baseline}，< 0 为改善")
    axes[1].set_xlim(-3, 103)
    has_series = set()
    for panel, axis in enumerate(axes):
        picks = SHAPES if panel < 2 else COUNT_MODELS
        for row, face in zip(rows, face_rows, strict=True):
            if panel == 0:
                data = deltas(spatial, face, "mass_nll", ("gaussian",), SHAPES)
            elif panel == 1:
                data = capture(spatial, face)
            else:
                data = deltas(count, face, "count_nll", ("constant", "gaussian"), (*COUNT_MODELS, "gaussian", "gaussian_nn"))
                if "constant" not in data and "gaussian" in data:
                    picks = SHAPES
                else:
                    picks = COUNT_MODELS
            if not data:
                axis.text(.5, row, "无可评分样本", transform=axis.get_yaxis_transform(), ha="center",
                          va="center", fontsize=9, color="#75848f")
                continue
            for listing, bump in zip(picks, (-.21, 0, .21), strict=True):
                if listing in data:
                    point(axis, data[listing], row + bump, listing)
                    has_series.add(listing)
    handles = [Line2D([0], [0], marker=MARKERS.get(arm, "s"), linestyle="none", label=LABELS[arm],
                      color=COLORS[arm], markersize=6) for arm in dict.fromkeys((*SHAPES, *COUNT_MODELS)) if arm in has_series]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(5, len(handles)), frameon=False, fontsize=9)
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


def area_outline(mass, x, y):
    cell = np.multiply.outer(np.diff(x), np.diff(y)).ravel()
    order = np.argsort(-mass.ravel() / cell, kind="stable")
    edge = np.searchsorted(np.cumsum(cell[order]), 0.05 * cell.sum()) + 1
    mask = np.zeros(mass.size, dtype=np.int8)
    mask[order[:edge]] = 1
    return mask.reshape(mass.shape)


def draw_examples(folder):
    cases = []
    for face in FACES:
        path = folder / face / "example.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                cases.append((face, {key: archive[key] for key in archive.files}))
    if not cases:
        return False
    variants = tuple(arm for arm in SHAPES if all(f"{arm}_xy" in data for _, data in cases))
    if len(variants) < 2:
        raise ValueError("Examples require the same spatial forecast fields on each illustrated face")
    fig = plt.figure(figsize=(12.8, 2.85 * len(cases) + .65), layout="constrained")
    layout = fig.add_gridspec(
        len(cases) + 1,
        len(variants) + 1,
        height_ratios=[1] * len(cases) + [.13],
        width_ratios=[1] * len(variants) + [.055],
    )
    fig.suptitle("整面留出后的平面落点图　|　同面同色标", x=.04, ha="left", fontsize=17)
    for row, (face, case) in enumerate(cases):
        x, y = case["x_edges"], case["y_edges"]
        centers = ((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2)
        areas = np.multiply.outer(np.diff(x), np.diff(y))
        peak = max((case[f"{arm}_xy"] / areas).max() for arm in variants)
        norm = LogNorm(peak / 350, peak)
        front_x = float(case["face_x"])
        date = str(case["date"])
        target = case["observed_xy"]
        for col, arm in enumerate(variants):
            axis = fig.add_subplot(layout[row, col])
            mass = case[f"{arm}_xy"]
            panel = axis.pcolormesh(x, y, (mass / areas).T, cmap="magma", norm=norm, shading="flat", rasterized=True)
            axis.contour(*centers, area_outline(mass, x, y).T, levels=[.5], colors=["#efedf8"], linewidths=.8)
            if np.isfinite(front_x):
                axis.plot([front_x, front_x], case["face_y_bounds"], color="#83d5ee", linestyle="--", linewidth=1.35)
                axis.set_xlim(max(x[0], front_x - 540), min(x[-1], front_x + 540))
            if len(target):
                axis.scatter(target[:, 0], target[:, 1], s=28, facecolor="none", edgecolor="#8dfcf3", linewidth=1.3)
            axis.set_ylim(y[0], y[-1])
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(f"{face}　{date}　评分事件 {len(target)} 条　{LABELS[arm]}" if col == 0 else LABELS[arm],
                           loc="left", fontsize=9.5)
            axis.tick_params(labelsize=8, length=2)
            if col == 0:
                axis.set_ylabel("本地 Y（m）", fontsize=8)
            if row == len(cases)-1:
                axis.set_xlabel("本地 X（m）", fontsize=8)
        bar = fig.colorbar(panel, cax=fig.add_subplot(layout[row, -1]), extend="min")
        bar.ax.tick_params(labelsize=8)
        bar.set_label("条件落点密度", fontsize=8)
    notes = fig.add_subplot(layout[-1, :])
    notes.set_axis_off()
    notes.legend(handles=[
        Line2D([0], [0], color="#7c7887", label="全域最高密度的 5% 面积"),
        Line2D([0], [0], color="#476f8b", linestyle="--", label="可用的推进线"),
        Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor="#228880", linestyle="none", label="评分事件"),
    ], loc="center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(folder / "loo_examples.png", dpi=175, facecolor="white")
    plt.close(fig)
    return True


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results/cd")
    parser.add_argument("--count-results", type=Path)
    parser.add_argument("--cohort", default="main")
    parser.add_argument("--count-cohort", default="main")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--maps", action="store_true", help="Also render matched example NPZs if available")
    args = parser.parse_args()
    font()
    spatial = read_summary(args.results, args.cohort)
    count = read_summary(args.count_results or args.results, args.count_cohort)
    output = args.output or args.results / "loo_comparison.png"
    draw_comparison(spatial, count, output)
    print(f"Wrote {output}")
    if args.maps and draw_examples(args.results):
        print(f"Wrote {args.results / 'loo_examples.png'}")


if __name__ == "__main__":
    main()
