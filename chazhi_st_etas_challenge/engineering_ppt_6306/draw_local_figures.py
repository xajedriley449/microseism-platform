"""Draw the CAD partition example and current daily-input timeline for the slides."""
from pathlib import Path
from datetime import date, timedelta
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from shapely.geometry import shape, box

OUT = Path(__file__).resolve().parent
CODE = OUT.parents[1]
geo_path = CODE / "chazhi_6306_new2/stage05_domain/outputs/engineering_reference_polygons.geojson"
event_path = CODE / "chazhi_6306_new6/data/source/events_local.csv"
event_scores = OUT.parent / "trained_optimization/6306/extended/evaluation_events.csv"
pos_path = CODE / "chazhi_6306_new6/data/reference/mining_positions_calibrated.csv"
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update({"font.family": font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),
                     "axes.unicode_minus": False, "font.size": 12, "text.color": "#162737",
                     "axes.labelcolor": "#34495a", "xtick.color": "#34495a", "ytick.color": "#34495a"})

shape_list = json.loads(geo_path.read_text(encoding="utf-8"))["features"]
geoms = {f["properties"]["id"]: shape(f["geometry"]) for f in shape_list}
panel, neighbor = geoms["6306_reference"], geoms["6305_mined_reference"].difference(geoms["6306_reference"])
target = date(2023, 6, 9)
lag = (target - timedelta(days=2)).isoformat()
rows = pd.read_csv(pos_path).set_index("source_day")
r = rows.loc[lag]
assert r.chainage_status == "reported_valid"
face = float(r.face_u_m)
domain = box(-50, 0, 1470, 535)
panel, neighbor = panel.intersection(domain), neighbor.intersection(domain)
ahead = panel.intersection(box(face, domain.bounds[1], domain.bounds[2], domain.bounds[3]))
back = panel.difference(ahead)
others = domain.difference(panel.union(neighbor))
catalog = pd.read_csv(event_path)
selected = pd.read_csv(event_scores).query("cohort == 'common'")
selected = selected.loc[selected.date.eq(target.isoformat()), ["event_id"]].merge(catalog, on="event_id")
assert len(selected) == 3

colors = ["#dceef7", "#b7dbd4", "#e7d5b4", "#f0f2f5"]
edge_colors = ["#427a9b", "#207162", "#a17c41", "#a6afb7"]
names = ["6306 面前", "6306 面后", "6305 邻采空区投影", "其余研究域"]
fig, ax = plt.subplots(figsize=(7.3, 3.7), constrained_layout=True)
for geom, color, edge in zip((others, ahead, back, neighbor), colors[-1:]+colors[:-1], edge_colors[-1:]+edge_colors[:-1], strict=True):
    for item in getattr(geom, "geoms", [geom]):
        if item.is_empty or item.geom_type != "Polygon":
            continue
        coords = np.asarray(item.exterior.coords)
        ax.fill(coords[:, 0], coords[:, 1], fc=color, ec=edge, linewidth=1.1)
ax.plot([face, face], [r.v_min_m, r.v_max_m], color="#0c4470", lw=2.2, zorder=6)
ax.scatter(selected.local_x_m, selected.local_y_m, c="#b62939", s=48, edgecolor="#fff", linewidth=0.8, zorder=8)
ax.annotate("起报采用的回采线", (face, r.v_min_m+9), xytext=(face-55, 53), ha="right",
            arrowprops={"arrowstyle":"-", "color":"#0c4470", "lw":1.2}, color="#0c4470", fontsize=12)
ax.set_xlim(-55, 1485)
ax.set_ylim(-15, 555)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("推进方向 X / m")
ax.set_ylabel("横向 Y / m")
ax.set_xticks([0, 300, 600, 900, 1200, 1470])
ax.set_yticks([0, 150, 300, 450])
legend = [Patch(facecolor=c, edgecolor=e, label=n) for c,e,n in zip(colors,edge_colors,names,strict=True)]
legend.append(plt.Line2D([0],[0], color="#b62939", marker="o", lw=0, label="目标日目录落点"))
ax.legend(handles=legend,ncol=3,loc="upper center",bbox_to_anchor=(0.5,-0.22),frameon=False,
          fontsize=10, handlelength=1.1,columnspacing=1.1)
fig.savefig(OUT / "cad_zones.png", dpi=220, facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.0, 3.2), layout="constrained")
ax.set_axis_off()
for i in range(9):
    x0 = i*0.78
    ax.add_patch(Rectangle((x0, 0.70), 0.62, 0.63, color="#e0eff9", ec="#77aacc", lw=1.3))
    ax.text(x0+0.31, 1.01, f"d−{9-i}", ha="center", va="center", fontsize=13, color="#135477")
ax.plot([7.05,7.05],[0.45,1.58], color="#61798c", ls="--", lw=1.1)
ax.add_patch(Rectangle((7.32, 0.70), 0.62, 0.63, facecolor="#f1e7d6", edgecolor="#c2a475", lw=1.3))
ax.text(7.63, 1.01, "d", ha="center", va="center", fontsize=14, color="#745833")
ax.text(3.42, 1.58, "目标日前九个自然日", ha="center", va="center", fontsize=17, fontweight="bold")
ax.text(3.42, 0.29, "每天生成 XY、XZ、YZ 三张分组计数图", ha="center", va="center", fontsize=14)
ax.text(7.63, 1.58, "目标日", ha="center", va="center", fontsize=17, fontweight="bold")
ax.text(7.63, 0.29, "用于标签与回验", ha="center", va="center", fontsize=13)
ax.set_xlim(-0.2, 8.1)
ax.set_ylim(0.0, 1.85)
fig.savefig(OUT / "nine_daily_frames.png", dpi=220, bbox_inches="tight", facecolor="white")


