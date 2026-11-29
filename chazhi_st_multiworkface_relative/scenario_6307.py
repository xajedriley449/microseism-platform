"""Project a frozen relative XY field onto the 6307 CAD planning outline."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from model import RelativeGaussian, Workface


HERE = Path(__file__).resolve().parent
FRACTIONS = (0.0, 0.25, 0.50, 0.75, 1.0)


def geometry(positions, cut_indices, stop_indices):
    cut = positions[list(cut_indices)]
    stop = positions[list(stop_indices)]
    cut_center = cut.mean(axis=0)
    along = stop.mean(axis=0) - cut_center
    length = np.linalg.norm(along)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("The planned cut and stop lines must have distinct centers")
    along /= length
    across = np.array([-along[1], along[0]])
    if (cut[1] - cut[0]) @ across < 0:
        across = -across
    transform = np.stack((along, across), axis=1)
    return (positions - cut_center) @ transform, cut_center, transform, length


def grid_edges(low, high, step=5):
    return np.arange(np.floor(low / step) * step, (np.ceil(high / step) + 1) * step, step)


def plot_case(output, edges, vertices, fronts, fields):
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    figure = plt.figure(figsize=(12.5, 6.6), layout="constrained")
    layout = figure.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05])
    figure.suptitle("东滩 63上07 工作面　|　按计划推进位置的情景推演", x=0.045, ha="left", fontsize=18)
    peak = max(field.max() for field in fields)
    scale = LogNorm(vmin=peak / 220, vmax=peak)
    polygon = np.vstack((vertices, vertices[0]))
    for index, (fraction, front, field) in enumerate(zip(FRACTIONS, fronts, fields, strict=True)):
        axis = figure.add_subplot(layout[index // 3, index % 3])
        heatmap = axis.pcolormesh(*edges, field.T, cmap="magma", norm=scale, shading="flat", rasterized=True)
        axis.plot(*polygon.T, color="#e7e1ea", linewidth=1.0)
        axis.plot(*front.T, color="#52ede4", linewidth=2.0)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(f"{fraction:.0%} 计划进尺", loc="left", fontsize=12)
        axis.tick_params(labelsize=8, length=2)
        axis.set_xlabel("沿推进方向（m）", fontsize=9)
        if index % 3 == 0:
            axis.set_ylabel("横向距离（m）", fontsize=9)
    notes = figure.add_subplot(layout[1, 2])
    notes.set_axis_off()
    notes.text(0.07, 0.69, "白线　接续图里的计划轮廓\n蓝线　设定阶段的推进前缘\n\n场内色值是给定发生一条 C+D\n事件时的平面位置概率。\n源模型仅用 6306 训练期数据。",
               transform=notes.transAxes, fontsize=11, va="center", color="#242931", linespacing=1.55)
    bar = figure.colorbar(heatmap, cax=figure.add_subplot(layout[:, 3]), extend="min")
    bar.set_label("5 m 平面网格的条件概率", fontsize=10)
    bar.ax.tick_params(labelsize=8)
    figure.savefig(output / "6307_progress_scenarios.png", dpi=180, facecolor="white")
    plt.close(figure)


def run(packet, source_plan, output):
    positions = np.asarray(source_plan["vertices_cad_xy"], dtype=float)
    if positions.shape != (4, 2) or not np.isfinite(positions).all():
        raise ValueError("Four surveyed plan vertices in CAD units are required")
    cut_indices, stop_indices = source_plan["cut_indices"], source_plan["stop_indices"]
    if sorted([*cut_indices, *stop_indices]) != [0, 1, 2, 3] or len(cut_indices) != 2:
        raise ValueError("The plan needs two disjoint cut and stop edges")
    vertices, origin, transform, length = geometry(positions, cut_indices, stop_indices)
    cut = vertices[list(cut_indices)]
    stop = vertices[list(stop_indices)]
    edges = (grid_edges(vertices[:, 0].min() - 200, vertices[:, 0].max() + 200),
             grid_edges(vertices[:, 1].min() - 150, vertices[:, 1].max() + 150))
    centers = np.meshgrid(*[(axis[1:] + axis[:-1]) / 2 for axis in edges], indexing="ij")
    cad = np.stack(centers, axis=-1) @ transform.T + origin
    forecast = {tag: RelativeGaussian(**packet["spatial"][tag]) for tag in ("relative_width", "relative_m")}
    fronts, fields, stage_rows = [], [], []
    arrays = {"x_edges": edges[0], "y_edges": edges[1], "grid_cad_x_centers": cad[..., 0],
              "grid_cad_y_centers": cad[..., 1], "outline_cad_xy": positions, "outline_local_xy": vertices,
              "progress_fraction": np.array(FRACTIONS)}
    for fraction in FRACTIONS:
        front = (1 - fraction) * cut + fraction * stop
        midpoint = front.mean(axis=0)
        frame = Workface(midpoint[0], midpoint[1], abs(front[1, 1] - front[0, 1]))
        mass = {tag: model.field(edges, frame) for tag, model in forecast.items()}
        key = f"p{round(100 * fraction):03d}"
        for tag, field in mass.items():
            arrays[f"{key}_{tag}_conditional_xy"] = field
        arrays[f"{key}_front_cad_xy"] = front @ transform.T + origin
        fronts.append(front)
        fields.append(mass["relative_width"])
        stage_rows.append({"progress_fraction": fraction, "front_x_m": frame.front_x, "cross_center_m": frame.center_y,
                           "projected_width_m": frame.width, "front_end_to_end_skew_x_m": front[1, 0] - front[0, 0]})
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "6307_stage_fields.npz", **arrays)
    pd.DataFrame(stage_rows).to_csv(output / "6307_stage_geometry.csv", index=False)
    (output / "protocol.json").write_text(json.dumps({
        "model_source": packet["source"], "source_cutoff_inclusive": packet["source_cutoff_inclusive"],
        "plan": source_plan, "cut_to_stop_center_m": length, "origin_cad_xy": origin.tolist(),
        "local_to_cad_matrix": transform.tolist(), "spatial_support": "Plan polygon with presentation buffers along and across the face",
        "conditional_target": "Position of one C+D directory event; stage fractions carry no daily or full-period occurrence rate",
        "engineering_assumptions": "Linear interpolation along the two plan sides and midpoint front in an aligned rectangular frame",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_case(output, edges, vertices, fronts, fields)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=HERE / "results/source_model.json")
    parser.add_argument("--geometry", type=Path, default=HERE / "6307_plan_geometry.json")
    parser.add_argument("--output", type=Path, default=HERE / "6307_scenario")
    args = parser.parse_args()
    packet = json.loads(args.packet.read_text(encoding="utf-8"))
    plan = json.loads(args.geometry.read_text(encoding="utf-8"))
    run(packet, plan, args.output)


if __name__ == "__main__":
    main()
