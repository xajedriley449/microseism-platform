"""每窗导出两张六视图，使用实际格边界绘图。"""
import numpy as np
from matplotlib.colors import PowerNorm

import gaussian_reference as g
from common import plt


def render(directory, index, window, raw, smooth, edges, dpi, include_raw, sigma, mix):
    start = window["start_time"]
    prefix = f"{index:05d}_{start.replace(':', '').replace('-', '')}"
    for k, channel in enumerate(g.CHANNELS):
        kinds = [("Observed", raw), ("Estimated", smooth)] if include_raw else [("Estimated", smooth)]
        fig, axes = plt.subplots(2 * len(kinds), 3, figsize=(13, 3.15 * 2 * len(kinds)),
                                 layout="constrained", squeeze=False)
        try:
            for j, (name, (x, y)) in enumerate(g.VIEWS.items()):
                peak = max(fields[name][k].max() for _, fields in kinds)
                for row, (title, fields) in enumerate(kinds):
                    ax = axes[2 * row + j // 3, j % 3]
                    grid = fields[name][k]
                    mesh = ax.pcolormesh(edges[x], edges[y], np.ma.masked_less_equal(grid, 0),
                                         cmap="OrRd", norm=PowerNorm(.35, vmin=0, vmax=peak or 1),
                                         shading="flat")
                    ax.set(title=f"{name} | {title}", xlabel=f"{x} ({'h' if x == 'T' else 'm'})",
                           ylabel=f"{y} (m)")
                    if peak > 0:
                        ticks = peak * np.linspace(0, 1, 4) ** (1 / .35)
                        fig.colorbar(mesh, ax=ax, ticks=ticks, format="%.3g",
                                     label="Count / cell" if k == 0 else "J / cell")
                    if not grid.any():
                        ax.text(.5, .5, "Zero recorded mass", transform=ax.transAxes,
                                ha="center", va="center")
            fig.suptitle(f"6306 | {start} to {window['end_time']} | {window['split']}\n"
                         f"{channel} | {window['events']} events | "
                         f"sigma XYZ/T = {tuple(sigma)} | Gaussian fraction = {mix:g}")
            fig.savefig(directory / f"{prefix}_{channel}.png", dpi=dpi)
        finally:
            plt.close(fig)
