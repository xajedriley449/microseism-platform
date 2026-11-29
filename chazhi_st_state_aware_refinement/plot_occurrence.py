"""Combine the checked rate and location heads on one active and one zero-advance day."""

import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import torch

from neural_refine import HERE, Residual, SiteGrid
from plot_refinement import install_font
from data import load_site
from model import RelativeGaussian


OUTPUT = HERE / "rate"
ARM = "source_active_local_idle_1208"
CASES = (("2023-04-01", "正常推进样例"), ("2023-08-15", "持续零推进样例"))


def main():
    install_font()
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = HERE / "neural/6306_to_1208"
    lock = json.loads((source / "locked_model.json").read_text(encoding="utf-8"))
    models = []
    for weights in sorted(source.glob("residual_seed*.pt")):
        model = Residual().to(device)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        models.append(model.eval())
    if len(models) != len(lock["selected_epochs"]):
        raise ValueError("The complete locked source ensemble is required")
    target = load_site("1208")
    grid = SiteGrid(target, RelativeGaussian(**lock["base"]), lock["location"], lock["scale"], device)
    rates = pd.read_csv(OUTPUT / "daily_rates.csv", dtype={"site": str}).query("site == '1208'").set_index("date")
    records = []
    for stamp, label in CASES:
        index = int(np.flatnonzero(target.dates == stamp)[0])
        p = grid.field(index, models)
        rate = rates.loc[stamp, ARM]
        q = -np.expm1(-rate * p)
        records.append((stamp, label, grid.frames[index], p, q, rate, int(rates.loc[stamp, "n_cd"])))
    peak_p = max(pair[3].max() for pair in records)
    peak_q = max(pair[4].max() for pair in records)
    norms = (LogNorm(peak_p / 350, peak_p), LogNorm(peak_q / 30_000, peak_q))
    figure = plt.figure(figsize=(10.6, 6.7), layout="constrained")
    layout = figure.add_gridspec(3, 4, width_ratios=[1, 0.035, 1, 0.035], height_ratios=[1,1,.18])
    figure.suptitle("1208 回放　|　停采时压低发生概率，位置图仍保留分布", x=0.04, ha="left", fontsize=17)
    for row, (stamp, label, frame, p, q, rate, observed) in enumerate(records):
        for col, (mass, norm) in enumerate(zip((p,q), norms, strict=True)):
            axis = figure.add_subplot(layout[row, 2*col])
            panel = axis.pcolormesh(*target.edges, mass.T, cmap="magma", norm=norm, rasterized=True)
            axis.plot([frame.front_x]*2, [frame.center_y-frame.width/2, frame.center_y+frame.width/2],
                      linestyle="--", color="#75c7f3", linewidth=1.4)
            x, y = target.edges
            axis.set(xlim=(max(x[0], frame.front_x-540), min(x[-1],frame.front_x+500)), ylim=(y[0],y[-1]))
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(f"{stamp} {label}  |  实测 {observed} 条" if col == 0 else
                           f"全域预计 {rate:.3f} 次，至少一次 {(-np.expm1(-rate)):.1%}", loc="left", fontsize=11)
            axis.tick_params(labelsize=8, length=2)
            if row == 1:
                axis.set_xlabel("本地 X（m）", fontsize=9)
            if col == 0:
                axis.set_ylabel("本地 Y（m）", fontsize=9)
            if row == 1:
                bar = figure.colorbar(panel, cax=figure.add_subplot(layout[:2, 2*col+1]), extend="min")
                bar.set_label("给定一震的落点概率" if col == 0 else "该格至少发生一震的概率", fontsize=9)
                bar.ax.tick_params(labelsize=8)
    note = figure.add_subplot(layout[2, :]); note.set_axis_off()
    note.text(0.01, .55, "左列用 6306 训练的空间模型。右列加入次数率，停采参数用 1208 较早资料校准。两行分别按同一列色标比较。",
              fontsize=9, transform=note.transAxes, color="#384252", va="center")
    figure.savefig(OUTPUT / "1208_active_pause_occurrence.png", dpi=175, facecolor="white")
    plt.close(figure)
    np.savez_compressed(OUTPUT / "1208_active_pause_occurrence.npz", x=target.edges[0], y=target.edges[1],
                        dates=[row[0] for row in records], conditional=np.stack([row[3] for row in records]),
                        occurrence=np.stack([row[4] for row in records]), expected_count=[row[5] for row in records])


if __name__ == "__main__":
    main()
