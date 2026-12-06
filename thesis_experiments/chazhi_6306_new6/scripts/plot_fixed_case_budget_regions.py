"""Plot exact projections of frozen XYZ budget regions for the fixed thesis case."""

import json

from plot_aligned_budget_coverage import OUT, SELECTION, kde

from matplotlib import font_manager, patheffects, pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from spatial_metric_repair import stable_budget_mask


DATE = "2023-06-09"
BUDGETS = (0.01, 0.05)
PALE, DARK = "#BFE2E5", "#30838D"
HIT, MISS = "#8A2421", "#A25214"


def masks_and_records(fields, events, axes, volume):
    reference = {
        (row["method"], row["event_id"], float(row["budget"])): row
        for row in kde.read_csv(OUT / "event_metrics.csv")
        if row["date"] == DATE and row["view"] == "XYZ" and float(row["budget"]) in BUDGETS
    }
    field_masks = {}
    records = []
    for method, field in fields.items():
        masks = {budget: stable_budget_mask(field, volume, budget) for budget in BUDGETS}
        assert np.all(~masks[0.01] | masks[0.05])
        field_masks[method] = masks
        for budget, mask in masks.items():
            covered_volume = float(volume[mask].sum() / volume.sum())
            for number, row in enumerate(events, start=1):
                index = kde.event_index(row, "XYZ")
                point = kde.event_point(row, "XYZ")
                hit = int(mask[index])
                distance = kde.point_to_selected_regions(point, mask, axes[::-1])
                previous = reference.pop((method, row["event_id"], budget))
                assert hit == int(previous["hit"])
                assert abs(distance - float(previous["distance_m"])) < 1e-9
                records.append({
                    "date": DATE,
                    "event_number": number,
                    "source_row": row["source_row"],
                    "event_id": row["event_id"],
                    "energy_band": row["energy_band"],
                    "x_m": point[2],
                    "y_m": point[1],
                    "z_m": point[0],
                    "method": method,
                    "nominal_budget": budget,
                    "realized_volume_budget": covered_volume,
                    "xyz_hit": hit,
                    "xyz_distance_m": distance,
                    "xy_footprint_overlap": int(mask.any(axis=0)[index[1], index[2]]),
                    "xz_footprint_overlap": int(mask.any(axis=1)[index[0], index[2]]),
                })
    assert not reference
    return field_masks, records


def plot(field_masks, records, axes):
    font = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": font.get_name(), "font.size": 8.5, "pdf.fonttype": 42})
    xe, ye, ze = axes
    # The displayed X range includes every selected cell of both methods;
    # Y and Z show the full extent of the calculation domain.
    selected_x = np.logical_or.reduce([
        masks[0.05].any(axis=(0, 1)) for masks in field_masks.values()
    ])
    x_start, x_end = np.flatnonzero(selected_x)[[0, -1]]
    xlim = (
        max(xe[0], np.floor((xe[x_start] - 25) / 50) * 50),
        min(xe[-1], np.ceil((xe[x_end + 1] + 25) / 50) * 50),
    )
    cmap = ListedColormap(["white", PALE, DARK])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    fig, panels = plt.subplots(
        2, 2, figsize=(5.72, 4.35), sharex=True, sharey="row",
        gridspec_kw={"height_ratios": (np.ptp(ye), np.ptp(ze))},
    )
    for c, (method, masks) in enumerate(field_masks.items()):
        case = [row for row in records if row["method"] == method and row["nominal_budget"] == 0.01]
        for r, (view, vertical, projected_axis, label) in enumerate(
            (("XY", ye, 0, "局部 Y / m"), ("XZ", ze, 1, "目录 Z / m"))
        ):
            ax = panels[r, c]
            footprint = masks[0.05].any(axis=projected_axis).astype(np.uint8)
            footprint += masks[0.01].any(axis=projected_axis)
            ax.pcolormesh(xe, vertical, footprint, cmap=cmap, norm=norm, shading="flat", rasterized=True)
            ax.text(0.02, 0.97, f"({chr(97 + 2 * r + c)}) {view}", va="top", transform=ax.transAxes)
            for row in case:
                x = row["x_m"]
                v = row["y_m"] if view == "XY" else row["z_m"]
                hit = row["xyz_hit"]
                ax.scatter(
                    x, v, marker="o" if hit else "X", s=23, facecolor=HIT if hit else MISS,
                    edgecolor="white", linewidths=0.6, zorder=3,
                )
                offset = (3, -9) if view == "XZ" and row["event_number"] == 3 else (3, 3)
                ax.annotate(
                    row["event_number"], (x, v), xytext=offset, textcoords="offset points",
                    color="#212025", fontsize=8, zorder=4,
                    path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
                )
            ax.set(xlim=xlim, ylim=(vertical[0], vertical[-1]), aspect="equal")
            if r == 0:
                ax.set_title("三视图模型 T" if method == "T" else "AB 历史 KDE", pad=4)
            else:
                ax.set_xlabel("局部 X / m", labelpad=1)
            if c == 0:
                ax.set_ylabel(label, labelpad=2)
            ax.set_yticks(np.arange(0, 501, 100) if view == "XY" else np.arange(-600, -299, 100))
            ax.set_xticks(np.arange(600, 1251, 200))
            ax.tick_params(length=2.5, pad=2)

    handles = [
        Patch(facecolor=DARK, label="1% 三维选区投影"),
        Line2D([], [], ls="none", marker="o", markerfacecolor=HIT,
               markeredgecolor="white", label="1% 三维命中"),
        Patch(facecolor=PALE, label="5% 投影扩展范围"),
        Line2D([], [], ls="none", marker="X", markerfacecolor=MISS,
               markeredgecolor="white", label="仅 5% 三维命中"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               handlelength=1.5, columnspacing=1.3)
    fig.tight_layout(rect=(0, 0.12, 1, 0.99), pad=0.6, h_pad=0.65)
    for suffix in (".png", ".pdf"):
        fig.savefig(OUT / ("fixed_case_2023-06-09_volume_regions" + suffix), dpi=400)
    plt.close(fig)


def main():
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    candidate = kde.Candidate(**selection["selected_global"])
    assert candidate == kde.Candidate("AB", 40, 80)
    axes = kde.domain_axes(kde.DOMAIN)
    volume = kde.measures(*axes)["XYZ"]
    events = kde.target_events("evaluation", axes[::-1])[DATE]
    assert len(events) == 3 and all(int(row["energy_band"]) == 2 for row in events)
    points = kde.history(DATE, candidate.source, kde.catalog_by_date(axes[::-1]))
    fields = {
        "T": kde.frozen_t(kde.load_t_manifests()[("evaluation", DATE)], volume.shape),
        candidate.method: kde.dense_mass(kde.kernel_axes(points, axes[::-1], candidate), volume),
    }
    masks, rows = masks_and_records(fields, events, axes, volume)
    plot(masks, rows, axes)
    kde.write_csv(OUT / "fixed_case_2023-06-09_xyz_hits.csv", rows)


if __name__ == "__main__":
    main()
