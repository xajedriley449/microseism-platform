from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def make_plots(events, grid, config, root, output, polygon=None, intervals=None):
    high = events.energy_band == 3
    high_label = f"E >= {config['energy_band_edges_j'][-1]:g} J"
    colors = np.log10(events.energy_j.to_numpy())
    low, upper = np.asarray(grid["min_xyz_m"]), np.asarray(grid["max_xyz_m"])
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    pairs = [("world_x_m", "world_y_m", "World XY / original catalog"),
             ("local_x_m", "local_y_m", "Local XY / all events retained"),
             ("local_x_m", "z_m", "Local XZ / Z datum pending verification"),
             ("local_y_m", "z_m", "Local YZ / Z datum pending verification")]
    for ax, (x, y, title) in zip(axes.flat, pairs):
        if x == "local_x_m" and y == "local_y_m":
            bg = Path(root) / config["geometry"]["background_path"]
            if bg.exists():
                ax.imshow(plt.imread(bg), extent=config["geometry"]["background_local_extent_m"], origin=config["geometry"]["background_origin"], alpha=.55, zorder=0)
            if polygon is not None:
                closed = np.vstack([polygon, polygon[0]])
                ax.plot(closed[:, 0], closed[:, 1], color="green", lw=1.6, label="Supplied face polygon")
        dots = ax.scatter(events[x], events[y], c=colors, s=6, alpha=.45, cmap="viridis", vmin=colors.min(), vmax=colors.max(), zorder=2, rasterized=True)
        ax.scatter(events.loc[high, x], events.loc[high, y], s=42, facecolors="none", edgecolors="#c62925", linewidths=.9, label=high_label, zorder=3)
        if x != "world_x_m":
            a, b = ((0, 1) if y == "local_y_m" else (0, 2) if x == "local_x_m" else (1, 2))
            ax.add_patch(Rectangle((low[a], low[b]), upper[a] - low[a], upper[b] - low[b], fill=False, ls="--", ec="#1676b6", lw=1.3, label="Study grid (DRAFT if proposed)"))
        ax.set(xlabel=x + " [m]", ylabel=y + " [m]", title=title)
        ax.set_aspect("equal", adjustable="box")
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.tick_params(axis="x", labelrotation=20)
        ax.grid(alpha=.2)
        ax.legend(loc="best", fontsize=7)
    fig.colorbar(dots, ax=axes.ravel().tolist(), shrink=.6, label="log10(E / J)")
    fig.suptitle(f"{config['project']} | Geometry audit", fontsize=14)
    fig.savefig(output / "geometry_views.png", dpi=160)
    plt.close(fig)
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(events.local_x_m, events.local_y_m, events.z_m, c=colors, s=4, alpha=.2, cmap="viridis")
    ax.scatter(events.loc[high, "local_x_m"], events.loc[high, "local_y_m"], events.loc[high, "z_m"], c="#c62925", s=30, label=high_label)
    if intervals is not None:
        for _, row in intervals.iterrows():
            ax.plot([row.local_x_m] * 2, [row.local_y_m] * 2, [row.z_bottom_m, row.z_top_m], color="#131313", linewidth=2)
    ax.set(xlabel="local X [m]", ylabel="local Y [m]", zlabel="catalog Z [m]", title=f"3D event locations | {config['project']}")
    ax.xaxis.labelpad = 14
    ax.yaxis.labelpad = 12
    ax.zaxis.labelpad = 12
    ranges = np.maximum(np.ptp(events[["local_x_m", "local_y_m", "z_m"]].to_numpy(), axis=0), 1)
    ax.set_box_aspect(ranges)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "events_3d.png", dpi=160)
    plt.close(fig)
