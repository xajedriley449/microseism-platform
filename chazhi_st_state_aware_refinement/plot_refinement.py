"""Plot paired XY shapes and the CAD-aligned 6307 demonstration."""

import json
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

from neural_refine import HERE, Residual, SiteGrid
from model import RelativeGaussian


ROOT = HERE / "neural"


def install_font():
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False


def area_mask(mass, x, y, fraction=0.05):
    areas = np.multiply.outer(np.diff(x), np.diff(y)).ravel()
    ranking = np.argsort(-(mass.ravel() / areas), kind="stable")
    stop = np.searchsorted(np.cumsum(areas[ranking]), areas.sum() * fraction) + 1
    mask = np.zeros(mass.size, dtype=np.int8)
    mask[ranking[:stop]] = 1
    return mask.reshape(mass.shape)


def contours(axis, x, y, mass, visible=True):
    cx, cy = [(e[1:] + e[:-1]) / 2 for e in (x, y)]
    if visible:
        axis.contour(cx, cy, area_mask(mass, x, y).T, levels=[0.5], colors=["#e7e4ea"], linewidths=0.8)


def plot_heldout():
    groups = [("6306_local", "6306 同面留后"), ("1208_local", "1208 同面留后"),
              ("6306_to_1208", "6306 训练，1208 整面迁移")]
    figure = plt.figure(figsize=(11.7, 8.5), layout="constrained")
    layout = figure.add_gridspec(4, 3, width_ratios=[1, 1, 0.04], height_ratios=[1, 1, 1, 0.16])
    figure.suptitle("固定高斯与相对坐标神经修正　|　同日平面对照", x=0.05, ha="left", fontsize=18)
    maps = [dict(np.load(ROOT / case / "example.npz", allow_pickle=False)) for case, _ in groups]
    max_mass = max(data[variant].max() for data in maps for variant in ("gaussian", "neural_residual"))
    scale = LogNorm(vmin=max_mass / 350, vmax=max_mass)
    for row, (data, (_, label)) in enumerate(zip(maps, groups, strict=True)):
        for col, (variant, title) in enumerate((("gaussian", "固定高斯"), ("neural_residual", "神经网络修正"))):
            axis = figure.add_subplot(layout[row, col])
            x, y, mass = data["x"], data["y"], data[variant]
            panel = axis.pcolormesh(x, y, mass.T, cmap="magma", norm=scale, shading="flat", rasterized=True)
            contours(axis, x, y, mass)
            face = float(data["face"])
            axis.plot([face] * 2, [data["y_min"], data["y_max"]], color="#7bb8df", linewidth=1.6, linestyle="--")
            targets = data["points"]
            axis.scatter(targets[:, 0], targets[:, 1], s=34, facecolor="none", edgecolor="#75fcf2", linewidth=1.3)
            axis.set_xlim(max(face - 500, x[0]), min(face + 580, x[-1]))
            axis.set_ylim(y[0], y[-1])
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(f"{label}　{title}" if col == 0 else title, loc="left", fontsize=11)
            axis.tick_params(labelsize=8, length=2)
            if col == 0:
                axis.set_ylabel("本地 Y（m）", fontsize=9)
            if row == 2:
                axis.set_xlabel("本地 X（m）", fontsize=9)
    legend = figure.add_subplot(layout[3, :]); legend.set_axis_off()
    legend.legend(handles=[Line2D([0],[0],color="#586173",label="全评估域最高密度的 5% 面积"),
        Line2D([0],[0],color="#567fa5",linestyle="--",label="推进线"),
        Line2D([0],[0],marker="o",markerfacecolor="none",markeredgecolor="#278c84",linestyle="none",label="实际 C+D")],
        loc="center", ncol=3, frameon=False, fontsize=10)
    bar = figure.colorbar(panel, cax=figure.add_subplot(layout[:3, 2]), extend="min")
    bar.set_label("给定一次 C+D 的平面格概率", fontsize=10)
    figure.savefig(ROOT / "heldout_xy_comparison.png", dpi=175, facecolor="white")
    plt.close(figure)


def create_6307_demo():
    previous = HERE.parent / "chazhi_st_multiworkface_relative/6307_scenario"
    archive = ROOT / "6306_to_1208"
    lock = json.loads((archive / "locked_model.json").read_text(encoding="utf-8"))
    with np.load(previous / "6307_stage_fields.npz", allow_pickle=False) as raw:
        x, y = raw["x_edges"], raw["y_edges"]
        outline = raw["outline_local_xy"]
        cad_x, cad_y = raw["grid_cad_x_centers"], raw["grid_cad_y_centers"]
    frame = pd.read_csv(previous / "6307_stage_geometry.csv").query("progress_fraction == 0.5").iloc[0]
    scenario = SimpleNamespace(name="6307", dates=["hypothetical_mid_plan"], edges=(x, y),
        face_x=[frame.front_x_m], y_center=[frame.cross_center_m], y_width=[frame.projected_width_m],
        event_day=np.array([], dtype=int), event_energy=np.array([]), advance=np.array([[2., 6., 14.]]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ensemble = []
    for weights in sorted(archive.glob("residual_seed*.pt")):
        model = Residual().to(device)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        ensemble.append(model.eval())
    if len(ensemble) != len(lock["selected_epochs"]):
        raise ValueError("Published scenario requires the full locked source-only ensemble")
    grid = SiteGrid(scenario, RelativeGaussian(**lock["base"]), lock["location"], lock["scale"], device)
    gaussian, corrected = grid.field(0), grid.field(0, ensemble)
    np.savez_compressed(ROOT / "6307_50pct_neural_xy.npz", gaussian=gaussian, neural=corrected, x=x, y=y,
                        grid_cad_x_centers=cad_x, grid_cad_y_centers=cad_y, outline_local_xy=outline,
                        rate_scenario_m_per_day=np.asarray(2.0))
    figure, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), layout="constrained")
    figure.suptitle("6307 计划进尺 50%　|　同一推进线，假设连续均匀推进 2 m/日", x=0.045, ha="left", fontsize=16)
    peak = max(gaussian.max(), corrected.max())
    scale = LogNorm(peak / 250, peak)
    log_ratio = np.log(corrected / gaussian)
    limits = max(abs(log_ratio.min()), abs(log_ratio.max()), 0.05)
    plots = ((gaussian, "固定高斯", "magma", scale), (corrected, "6306 训练的神经修正", "magma", scale),
             (log_ratio, "修正后概率升降", "RdBu_r", TwoSlopeNorm(0, vmin=-limits, vmax=limits)))
    closed = np.vstack((outline, outline[0]))
    for num, (axis, (image, title, cmap, norm)) in enumerate(zip(axes, plots, strict=True)):
        axis.pcolormesh(x, y, image.T, cmap=cmap, norm=norm, shading="flat", rasterized=True)
        axis.plot(*closed.T, color="#eeeeee" if num < 2 else "#586173", linewidth=1.0)
        axis.plot([frame.front_x_m]*2, [frame.cross_center_m-frame.projected_width_m/2,
                                      frame.cross_center_m+frame.projected_width_m/2], color="#67f5e1" if num < 2 else "#23837a", linewidth=1.3)
        if num < 2:
            contours(axis, x, y, image)
        axis.set_xlim(frame.front_x_m - 480, frame.front_x_m + 480)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("沿推进方向（m）", fontsize=9)
        if num == 0:
            axis.set_ylabel("横向（m）", fontsize=9)
        axis.tick_params(labelsize=8, length=2)
    axes[2].text(0.025, 0.035, "红色升高，蓝色降低", transform=axes[2].transAxes, fontsize=9,
                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
    figure.savefig(ROOT / "6307_50pct_neural_xy.png", dpi=175, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    install_font()
    plot_heldout()
    create_6307_demo()
