"""Draw matching projections of the archived XYZ forecasts, without refitting any model."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from report_plots import plot_setup


DEFAULT_ROOT = HERE / "fits" / "7303_to_7304"
MODELS = {
    "reference": "逐震三维参考场",
    "xy_refinement": "参考场＋XY校正",
    "triview_refinement": "参考场＋三视图校正",
}
COLORS = {"reference": "#467798", "xy_refinement": "#006b5f", "triview_refinement": "#b3452e"}
VIEWS = (("XY 平面", 2, 0, 1), ("XZ 纵剖面", 1, 0, 2), ("YZ 横剖面", 0, 1, 2))
AXIS_NAMES = ("推进方向 X (m)", "横向位置 Y (m)", "垂向位置 Z (m)")


def read_case(file):
    with np.load(file, allow_pickle=False) as packet:
        date = str(packet["date"].item())
        edges = [np.asarray(packet[f"edges_{axis}"], dtype=float) for axis in "xyz"]
        obs, history = [np.asarray(packet[k], dtype=float).reshape(-1, 3) for k in ("obs_xyz", "past_xyz")]
        masses = {model: packet[model] for model in MODELS}
        front_x = float(packet["front_x"].item()) if "front_x" in packet.files else np.nan
    shape = tuple(len(edge) - 1 for edge in edges)
    for model, mass in masses.items():
        if mass.shape != shape or not np.isfinite(mass).all() or mass.min() < 0:
            raise ValueError(f"{file}: invalid voxel field {model}")
        np.testing.assert_allclose(mass.sum(dtype=float), 1., rtol=0., atol=2e-5)
    for axis, edge in enumerate(edges):
        if not np.isfinite(edge).all() or not (np.diff(edge) > 0).all():
            raise ValueError(f"{file}: invalid voxel edges")
        if not ((obs[:, axis] >= edge[0]) & (obs[:, axis] <= edge[-1])).all():
            raise ValueError(f"{file}: observed target outside the common scoring grid")
    return date, edges, obs, history, masses, front_x


def limits(ax, edges, ix, iy):
    ax.set(xlim=edges[ix][[0, -1]], ylim=edges[iy][[0, -1]])
    ax.set_aspect("equal", adjustable="box")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, width=.65, length=3)


def projections(plt, file, output, title, formats):
    from matplotlib.colors import PowerNorm
    from matplotlib.lines import Line2D

    date, edges, obs, history, masses, front_x = read_case(file)
    fig, axs = plt.subplots(3, 3, figsize=(13.2, 9.8), layout="constrained")
    fig.get_layout_engine().set(h_pad=.105, hspace=.03, w_pad=.04)
    fig.suptitle(f"{title}  |  {date}\n同一三维评分网格与当日 {len(obs)} 起目标事件",
                 fontsize=15, fontweight="bold")
    for row, (name, reduce, ix, iy) in enumerate(VIEWS):
        cell_area = np.outer(np.diff(edges[ix]), np.diff(edges[iy]))
        fields = [mass.sum(axis=reduce, dtype=float) / cell_area * 1e6 for mass in masses.values()]
        limit = max(float(np.quantile(np.concatenate([k.ravel() for k in fields]), .998)), 1e-10)
        norm = PowerNorm(gamma=.64, vmin=0, vmax=limit)
        for col, (field, model) in enumerate(zip(fields, masses, strict=True)):
            ax = axs[row, col]
            image = ax.pcolormesh(edges[ix], edges[iy], field.T, cmap="YlOrRd", norm=norm,
                                  shading="flat", rasterized=True)
            if ix == 0 and np.isfinite(front_x):
                ax.axvline(front_x, ls="--", color="#65727c", linewidth=.8, alpha=.8)
            if len(history):
                ax.scatter(history[:, ix], history[:, iy], s=7, marker="+", c="#515962", linewidths=.6, alpha=.35)
            if len(obs):
                ax.scatter(obs[:, ix], obs[:, iy], s=22, facecolors="none", edgecolors="#fbfafa", linewidths=2.0)
                ax.scatter(obs[:, ix], obs[:, iy], s=22, facecolors="none", edgecolors="#113b5d", linewidths=.8)
            limits(ax, edges, ix, iy)
            if row == 0:
                ax.set_title(MODELS[model], fontsize=11.5, fontweight="bold")
            ax.set_xlabel(AXIS_NAMES[ix], fontsize=9)
            if col == 0:
                ax.set_ylabel(name + "\n" + AXIS_NAMES[iy], fontsize=9)
        cb = fig.colorbar(image, ax=list(axs[row]), location="right", shrink=.68, pad=.025, extend="max")
        cb.ax.tick_params(labelsize=8)
        cb.set_label("位置密度 (%/公顷)", fontsize=9)
    handles = [
        Line2D([0], [0], marker="o", color="#113b5d", markerfacecolor="none", linestyle="none", label="当日实测目标事件"),
        Line2D([0], [0], marker="+", color="#515962", linestyle="none", label="此前可用的目录点"),
    ]
    if np.isfinite(front_x):
        handles.append(Line2D([0], [0], ls="--", color="#65727c", label="已知推进线的 X 坐标"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False, fontsize=9)
    for suffix in formats:
        fig.savefig(output / f"三视图_同日对照_{date}.{suffix}", dpi=155, bbox_inches="tight")
    plt.close(fig)


def vertical_profile(plt, files, output, title, formats):
    fig, axs = plt.subplots(1, len(files), figsize=(max(5.2, 3.9 * len(files)), 4.2), layout="constrained", squeeze=False)
    fig.suptitle(f"{title}  |  垂向位置分布", fontsize=15, fontweight="bold")
    for ax, file in zip(axs[0], files, strict=True):
        date, edges, obs, _, fields, _ = read_case(file)
        # Combine native layers into roughly 20 m bins while retaining the exact outer edges.
        z = edges[2]
        idx = np.unique(np.r_[0, np.searchsorted(z, np.arange(z[0] + 20., z[-1], 20.)), len(z) - 1])
        widths = np.diff(z[idx])
        obs_by_band = np.histogram(obs[:, 2], bins=z[idx])[0]
        if len(obs):
            ax.stairs(obs_by_band / len(obs) * 100 / widths, z[idx], orientation="horizontal",
                      fill=True, color="#a8b8c6", alpha=.35, label="当日实测位置")
        for arm, mass in fields.items():
            per_layer = mass.sum(axis=(0, 1), dtype=float)
            share = np.add.reduceat(per_layer, idx[:-1])
            ax.stairs(share * 100 / widths, z[idx], orientation="horizontal",
                      color=COLORS[arm], linewidth=1.55, label=MODELS[arm])
        ax.set(title=f"{date}　{len(obs)} 起", xlabel="位置密度 (%/m)", ylabel="垂向位置 Z (m)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axs[0, -1].legend(fontsize=8, framealpha=.9)
    for suffix in formats:
        fig.savefig(output / f"垂向分布.{suffix}", dpi=155, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Fold directory containing cases/")
    parser.add_argument("--dates", nargs="+", help="Choose from case archive stems")
    parser.add_argument("--title", default="7303 → 7304 跨工作面试验")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    files = sorted((args.root / "cases").glob("*.npz"))
    if args.dates:
        files = [f for f in files if f.stem in args.dates]
        if set(args.dates) != {f.stem for f in files}:
            raise ValueError("At least one requested date has no archived case")
    if not files:
        raise ValueError(f"No case archives found in {args.root / 'cases'}")
    output = args.root / "assessment"
    output.mkdir(exist_ok=True)
    plotter = plot_setup()
    formats = ("png", "pdf") if args.pdf else ("png",)
    for file in files:
        projections(plotter, file, output, args.title, formats)
    vertical_profile(plotter, files, output, args.title, formats)
    print(f"Rendered {len(files)} archived cases to {output}", flush=True)


if __name__ == "__main__":
    main()
