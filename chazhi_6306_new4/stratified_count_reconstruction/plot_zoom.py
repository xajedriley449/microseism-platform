"""只读绘制真实D级事件XZ重构的局部放大对比图。

入口：python stratified_count_reconstruction/plot_zoom.py
不重新计算扩散、插值或模型，只读取既有投影计数质量。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "zoom"
TOP_RANGE = (650.0, 1200.0, -595.0, -405.0)
BOTTOM_RANGE = (650.0, 1200.0, -580.0, -520.0)


def configure_style() -> None:
    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    for path in candidates:
        if path.exists():
            plt.rcParams["font.family"] = FontProperties(fname=str(path)).get_name()
            break
    else:
        installed = {item.name for item in fontManager.ttflist}
        for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP"):
            if name in installed:
                plt.rcParams["font.family"] = name
                break
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def load_inputs():
    # 四项均显式读取；JSON用于确认这是10条已知D事件的历史聚合重构。
    fields = np.load(ROOT / "projection_fields.npz")
    with (ROOT / "observed_D_events.csv").open(encoding="utf-8-sig", newline="") as handle:
        events = list(csv.DictReader(handle))
    with (ROOT / "layer_counts.csv").open(encoding="utf-8-sig", newline="") as handle:
        layers = list(csv.DictReader(handle))
    metadata = json.loads((ROOT / "math_check.json").read_text(encoding="utf-8"))

    x_edges = np.asarray(fields["x_edges"], dtype=np.float64)
    z_edges = np.asarray(fields["z_edges"], dtype=np.float64)
    dx = np.diff(x_edges)[None, :]
    dz = np.diff(z_edges)[:, None]
    if np.any(dx <= 0) or np.any(dz <= 0):
        raise ValueError("投影网格边界必须严格递增")
    density = {
        "普通高斯核重构": np.asarray(fields["gaussian_XZ"], dtype=np.float64) / (dz * dx),
        "地层感知＋分层计数守恒重构": np.asarray(fields["anchored_XZ"], dtype=np.float64) / (dz * dx),
    }
    xyz = np.asarray([[float(row["x_m"]), float(row["z_m"])] for row in events])
    if metadata.get("n_events") != len(events) or len(events) != 10:
        raise ValueError("既有元数据与D级事件CSV数量不一致")
    return x_edges, z_edges, density, xyz, layers


def in_view(xyz: np.ndarray, limits: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, z0, z1 = limits
    return (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= z0) & (xyz[:, 1] <= z1)


def draw() -> None:
    configure_style()
    x_edges, z_edges, density, xyz, layers = load_inputs()
    top_mask = in_view(xyz, TOP_RANGE)
    bottom_mask = in_view(xyz, BOTTOM_RANGE)
    if int(top_mask.sum()) != 10 or int(bottom_mask.sum()) != 8:
        raise ValueError(f"视窗事件数不符合约定：上排{top_mask.sum()}，下排{bottom_mask.sum()}")

    vmax = max(float(field.max()) for field in density.values())
    width_in = 15.8 / 2.54
    fig, axes = plt.subplots(2, 2, figsize=(width_in, 8.0), layout="constrained", facecolor="white")
    titles = list(density)
    image = None
    visible_layers = {"L06", "L07", "L08", "L09"}

    for col, title in enumerate(titles):
        field = density[title]
        for row, (limits, mask) in enumerate(((TOP_RANGE, top_mask), (BOTTOM_RANGE, bottom_mask))):
            ax = axes[row, col]
            image = ax.pcolormesh(
                x_edges,
                z_edges,
                field,
                cmap="Blues",
                vmin=0.0,
                vmax=vmax,
                shading="flat",
                rasterized=False,
                antialiased=False,
            )
            ax.scatter(
                xyz[mask, 0],
                xyz[mask, 1],
                s=22,
                facecolors="white",
                edgecolors="#b23b2a",
                linewidths=1.0,
                zorder=5,
                label="真实D级事件",
            )
            for layer in layers:
                boundary = float(layer["bottom"])
                if limits[2] <= boundary <= limits[3]:
                    ax.axhline(boundary, color="#777777", linewidth=0.45, alpha=0.75, zorder=3)
            ax.set_xlim(limits[0], limits[1])
            ax.set_ylim(limits[2], limits[3])
            ax.set_xlabel("X / m")
            ax.set_ylabel("Z / m")
            ax.set_title(title, pad=4)
            ax.tick_params(direction="out", length=2.5, width=0.6)
            ax.spines[["top", "right"]].set_visible(False)

            if row == 0:
                ax.text(
                    0.02,
                    0.97,
                    "全部10条事件区域",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    color="#202020",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.8},
                    zorder=7,
                )
                # 上排标出下排视窗；左右边界与当前视窗一致，因此略向内缩以保证可见。
                ax.add_patch(
                    Rectangle(
                        (BOTTOM_RANGE[0] + 2.0, BOTTOM_RANGE[2]),
                        BOTTOM_RANGE[1] - BOTTOM_RANGE[0] - 4.0,
                        BOTTOM_RANGE[3] - BOTTOM_RANGE[2],
                        fill=False,
                        edgecolor="#555555",
                        linewidth=0.75,
                        linestyle=(0, (3, 2)),
                        zorder=6,
                    )
                )
                if col == 0:
                    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none")
            else:
                ax.text(
                    0.98,
                    0.97,
                    "显示8/10条事件",
                    transform=ax.transAxes,
                    va="top",
                    ha="right",
                    color="#202020",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 1.8},
                    zorder=7,
                )
                for layer in layers:
                    if layer["layer"] not in visible_layers:
                        continue
                    top = min(float(layer["top"]), BOTTOM_RANGE[3])
                    bottom = max(float(layer["bottom"]), BOTTOM_RANGE[2])
                    if bottom >= top:
                        continue
                    ax.text(
                        658.0,
                        (top + bottom) / 2.0,
                        f'{layer["layer"]}  {layer["name"]}',
                        va="center",
                        ha="left",
                        fontsize=6.8,
                        color="#303030",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0},
                        zorder=7,
                    )

    assert image is not None
    colorbar = fig.colorbar(image, ax=axes, location="right", shrink=0.88, pad=0.025)
    colorbar.set_label("XZ投影计数密度 / (次/m²)")
    colorbar.ax.tick_params(labelsize=7, length=2.5)
    fig.suptitle("10条已知D级事件的历史聚合重构示例（视窗放大，完整研究域不变）", fontsize=9.5)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "real_D_reconstruction_zoom.png", dpi=600, facecolor="white")
    fig.savefig(OUT / "real_D_reconstruction_zoom.pdf", facecolor="white")
    plt.close(fig)
    print(json.dumps({"top_events": 10, "bottom_events": 8, "vmax_count_density_per_m2": vmax}, ensure_ascii=False))


if __name__ == "__main__":
    draw()