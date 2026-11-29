"""Render a paired spatial forecast date with one scale across all inputs."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
PANELS = (
    ("observed", "真实目录"), ("empty", "空历史"), ("uniform", "均匀随机点"),
    ("gaussian", "推进线附近的高斯随机点"), ("gaussian_direct", "沿推进线直接出分布"),
    ("feedback", "用预测位置生成下一天的历史"),
)


def main():
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    folder = HERE / "replay"
    with np.load(folder / "example_maps.npz", allow_pickle=False) as source:
        x, y = source["x_edges"], source["y_edges"]
        observed = source["observed_xyz"]
        face = float(source["face_x_d2"])
        date = str(source["date"])
        fields = [source[f"{key}_xy"] for key, _ in PANELS[:4]]
    with np.load(HERE / "controls" / f"case_{date}.npz", allow_pickle=False) as source:
        np.testing.assert_array_equal(x, source["x_edges"])
        np.testing.assert_array_equal(y, source["y_edges"])
        np.testing.assert_allclose(face, source["face_x_d2"], atol=1e-8, rtol=0)
        control_events = source["observed_xyz"]
        np.testing.assert_allclose(observed[np.lexsort(observed.T)], control_events[np.lexsort(control_events.T)],
                                   atol=1e-8, rtol=0)
        fields.append(source["gaussian_direct_xy"])
    with np.load(HERE / "feedback/example_maps.npz", allow_pickle=False) as source:
        assert date == str(source["date"])
        np.testing.assert_array_equal(x, source["x_edges"])
        np.testing.assert_array_equal(y, source["y_edges"])
        fields.append(source["feedback_xy"])
    for field in fields:
        assert field.shape == (len(y) - 1, len(x) - 1)
        np.testing.assert_allclose(field.sum(), 1.0, atol=1e-7, rtol=0)
    upper = max(field.max() for field in fields)
    scale = LogNorm(vmin=upper / 500, vmax=upper)
    figure = plt.figure(figsize=(13.6, 6.1), layout="constrained")
    grid = figure.add_gridspec(3, 4, width_ratios=[1, 1, 1, 0.045], height_ratios=[1, 1, 0.13])
    figure.suptitle(f"6306  |  {date}  |  同一天的空间预测对照", x=0.045, ha="left", fontsize=18)
    for index, ((_, title), field) in enumerate(zip(PANELS, fields, strict=True)):
        axis = figure.add_subplot(grid[index // 3, index % 3])
        panel = axis.pcolormesh(x, y, field, shading="flat", norm=scale, cmap="magma", rasterized=True)
        if np.isfinite(face):
            axis.axvline(face, color="#b7d6ef", linewidth=1.2, linestyle="--", alpha=0.9)
        axis.scatter(observed[:, 0], observed[:, 1], s=40, facecolors="none", edgecolors="#6df3ed", linewidth=1.5)
        axis.set_title(title, loc="left", fontsize=13)
        axis.set_xlim(x[0], x[-1])
        axis.set_ylim(y[0], y[-1])
        axis.set_aspect("equal", adjustable="box")
        axis.tick_params(labelsize=9, length=3)
        if index // 3 == 1:
            axis.set_xlabel("工作面局部 X（m）", fontsize=9)
        if index % 3 == 0:
            axis.set_ylabel("局部 Y（m）", fontsize=9)
    colorbar = figure.colorbar(panel, cax=figure.add_subplot(grid[:2, 3]), extend="min")
    colorbar.set_label("落入 XY 网格的条件概率", fontsize=10)
    colorbar.ax.tick_params(labelsize=8)
    legend_axis = figure.add_subplot(grid[2, :])
    legend_axis.set_axis_off()
    legend_axis.legend(handles=[
        Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor="#218b87",
               linestyle="none", label="当天实测 C+D（仅用于核对）"),
        Line2D([0], [0], color="#527996", linestyle="--", label="起报前两日推进线"),
    ], loc="center", ncol=2, frameon=False, fontsize=10)
    figure.savefig(folder / "spatial_comparison.png", dpi=175, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
