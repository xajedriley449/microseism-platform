"""Draw the registered 6306 four-zone cut for one real issue-date example."""
from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MultipleLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import box, shape

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
sys.path.insert(0, str(PROJECT / "regional_replay_6306"))
from replay_regions import MINING, POLYGONS, Regions, replay

TARGET = date(2023, 7, 15)
SOURCE = TARGET - timedelta(days=2)
INK = "#142D49"
ACCENT = "#BC4A2B"
COLOR = {
    "front": "#B5DBF1",
    "back": "#82A9CE",
    "neighbor": "#DCE4EE",
    "other": "#FBF8F0",
}


def fill(ax, group, face_color, edge="none", linewidth=0, hatch=None):
    polygons = [group] if group.geom_type == "Polygon" else group.geoms
    for item in polygons:
        if item.geom_type != "Polygon" or item.is_empty:
            continue
        xy = np.asarray(item.exterior.coords)
        ax.add_patch(Polygon(xy, closed=True, facecolor=face_color, edgecolor=edge,
                             linewidth=linewidth, hatch=hatch, joinstyle="round"))


def main():
    site = replay.frozen_replay.load_site("6306")
    x, y, _ = site.edges
    regions = Regions(x, y)
    limit = box(x[0], y[0], x[-1], y[-1])
    outline = regions.panel.intersection(limit)
    neighbor = regions.neighbor.intersection(limit)
    positions = pd.read_csv(MINING).set_index("source_day", verify_integrity=True)
    face = positions.loc[SOURCE.isoformat()]
    assert face.chainage_status == "reported_valid"
    assert face.position_kind == "cad_calibrated_proxy"
    u = float(face.face_u_m)
    back = outline.intersection(box(x[0], y[0], u, y[-1]))
    front = outline.intersection(box(u, y[0], x[-1], y[-1]))
    other = limit.difference(outline.union(neighbor))
    regions_to_draw = (front, back, neighbor, other)
    assert np.isclose(sum(p.area for p in regions_to_draw), limit.area)
    import shapely
    xx, yy = np.meshgrid(regions.x, regions.y, indexing="ij")
    centers = shapely.points(xx, yy)
    expected = regions.labels(u)
    mapped = np.stack([shapely.covers(area, centers) for area in regions_to_draw], axis=0)
    np.testing.assert_array_equal(mapped.sum(axis=0), 1)
    np.testing.assert_array_equal(mapped.argmax(axis=0), expected)
    daily = pd.read_csv(PROJECT / "regional_replay_6306/results/daily_regions.csv")
    replay_example = daily[daily.date.eq(TARGET.isoformat())]
    assert len(replay_example) == 4
    np.testing.assert_allclose(replay_example.face_x_m, u, atol=1e-8, rtol=0)
    for field in ("v_min_m", "v_max_m"):
        assert y[0] <= float(face[field]) <= y[-1]

    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font_bold = Path("C:/Windows/Fonts/msyhbd.ttc")
    for item in (font_path, font_bold):
        font_manager.fontManager.addfont(str(item))
    fam = font_manager.FontProperties(fname=font_path)
    heavy = font_manager.FontProperties(fname=font_bold)
    matplotlib.rcParams.update({"font.family": fam.get_name(), "axes.unicode_minus": False,
                                "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                                "font.size": 15, "hatch.linewidth": 0.5})

    fig = plt.figure(figsize=(11.2, 7.2), dpi=220, facecolor="white")
    fig.text(0.07, 0.90, "6306 工作面四区划分", color=INK, fontsize=31, fontproperties=heavy)
    fig.text(0.07, 0.836, "目标日 2023-07-15  ｜  回采线依据 2023-07-13（D−2）日报",
             color="#3B536C", fontsize=15, fontproperties=fam)
    ax = fig.add_axes([0.117, 0.262, 0.83, 0.52])
    # Underlying other area and visible unassigned CAD gaps.
    fill(ax, limit, COLOR["other"], edge="#C2B79E", linewidth=0.25, hatch="///")
    fill(ax, neighbor, COLOR["neighbor"], edge="#657A91", linewidth=1.1)
    fill(ax, back, COLOR["back"])
    fill(ax, front, COLOR["front"])
    fill(ax, outline, "none", edge="#1E466C", linewidth=1.7)
    ax.plot([u, u], [float(face.v_min_m), float(face.v_max_m)], color="white", lw=5.7,
            zorder=7, solid_capstyle="round")
    ax.plot([u, u], [float(face.v_min_m), float(face.v_max_m)], color=ACCENT, lw=3.0,
            zorder=8, solid_capstyle="round")
    ax.text(730, 402, "6305 邻采空区", ha="center", va="center", color=INK,
            fontproperties=heavy, fontsize=22)
    ax.text(467, 143, "6306 工作面后方", ha="center", va="center", color=INK,
            fontproperties=heavy, fontsize=21)
    ax.text(1229, 113, "6306 工作面前方", ha="center", va="center", color=INK,
            fontproperties=heavy, fontsize=16)
    ax.annotate("回采线", xy=(u, 218), xytext=(1205, 216), ha="center", va="center",
                color=ACCENT, fontsize=17, fontproperties=heavy,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none"},
                arrowprops={"color": ACCENT, "lw": 1.4, "arrowstyle": "-", "shrinkA": 4, "shrinkB": 3},
                zorder=9)
    ax.annotate("", xy=(1390, 45), xytext=(1090, 45),
                arrowprops={"color": "#1A517B", "lw": 1.8, "arrowstyle": "-|>", "mutation_scale": 16})
    ax.text(1231, 57, "推进方向", ha="center", va="bottom", color="#1A517B", fontsize=12,
            fontproperties=heavy)
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlim=(x[0]-13, x[-1]+13), ylim=(y[0]-9, y[-1]+9))
    ax.xaxis.set_major_locator(MultipleLocator(300))
    ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.set_xlabel("工作面轴向 u（m）", labelpad=8, fontproperties=fam, fontsize=14)
    ax.set_ylabel("横向 v（m）", labelpad=12, fontproperties=fam, fontsize=14)
    ax.tick_params(length=4, pad=4, width=0.8, labelsize=13, color="#64748B")
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("bottom", "left"):
        ax.spines[name].set_color("#8291A1")
    for item in ax.get_xticklabels() + ax.get_yticklabels():
        item.set_fontproperties(fam)
        item.set_fontsize(12)
    handles = [Patch(facecolor=COLOR["other"], edgecolor="#A89B84", hatch="///", label="其他区"),
               Line2D([0], [0], color=ACCENT, lw=3, label="回采线（D−2）")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.072, 0.163), ncol=2, frameon=False,
               labelcolor=INK, prop=font_manager.FontProperties(fname=font_path, size=15),
               handletextpad=0.65, columnspacing=1.8)
    fig.add_artist(Line2D([0.072, 0.94], [0.107, 0.107], color="#D6E0E9", linewidth=0.9))
    fig.text(0.072, 0.065, "按 CAD 配准平面划区。回采线为日报和月度进尺校准得到的位置。",
             color="#4D657B", fontproperties=fam, fontsize=12)

    image = OUT / "6306四区划分_20230715.png"
    fig.savefig(image, dpi=220, facecolor="white")
    plt.close(fig)
    audit = {"image": image.name, "target": TARGET.isoformat(), "D_minus_2_source": SOURCE.isoformat(),
             "face_u_m": u, "face_v_m": [float(face.v_min_m), float(face.v_max_m)],
             "verified_source_status": face.chainage_status, "position_kind": face.position_kind,
             "source_field_survey_verified": bool(face.survey_verified),
             "CAD_registration_source": str(POLYGONS), "production_calendar": str(MINING),
             "advance_axis": "+u", "display_area_m2": float(limit.area),
             "four_zone_areas_m2": [float(area.area) for area in regions_to_draw],
             "projected_voxel_centers": int(expected.size), "zone_assignment": "exact parity with published replay",
             "event_counts_displayed": False}
    (OUT / "map_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(image)


if __name__ == "__main__":
    main()
