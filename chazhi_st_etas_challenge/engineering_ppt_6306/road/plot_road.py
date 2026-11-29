"""Figure for retrospective CAD-road review at the fixed 400 m budget."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
from shapely.geometry import LineString, box

HERE = Path(__file__).resolve().parent
result = json.loads((HERE / "road_summary.json").read_text(encoding="utf-8"))
a = result["example"]
family = "Microsoft YaHei"
fontpath = Path("C:/Windows/Fonts/msyh.ttc")
if fontpath.exists():
    font_manager.fontManager.addfont(str(fontpath))
    family = font_manager.FontProperties(fname=str(fontpath)).get_name()
plt.rcParams.update({"font.family": family, "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.unicode_minus": False})
teal, blue, gray, dark = "#077C87", "#A0B3BF", "#AFBAC4", "#233748"
fig, (sx, sy) = plt.subplots(1, 2, figsize=(12.2, 5.4),
                            gridspec_kw={"width_ratios": [1.24, 1.0], "wspace": 0.30})
fig.subplots_adjust(top=0.77, bottom=0.26, left=0.075, right=0.97)
fig.text(0.076, 0.915, "6306 巷道区段等长度回放", color=dark, fontsize=24, weight="bold")
fig.text(0.076, 0.852, "每天优先复核 4 段 · 每段 100 m · 254 个留后日 · 137 条高能记录", color="#536579", fontsize=13)
face = a["face"]
selected = set(a["selected"]["reference"])
for i, segment in enumerate(a["segments"]):
    arr = np.array(segment["xy"])
    arr[:, 0] -= face
    if i in selected:
        poly = LineString(arr).buffer(50, cap_style=2).intersection(box(0, -60, 520, 350))
        px, py = poly.exterior.xy
        sx.fill(px, py, color=teal, alpha=0.12, linewidth=0, zorder=1)
    sx.plot(*arr.T, color=teal if i in selected else blue, lw=4, zorder=3, solid_capstyle="butt")
    if i in selected:
        midpoint = LineString(arr).interpolate(0.5, normalized=True)
        sx.text(midpoint.x, midpoint.y + (35 if segment["road"] == 1 else 14), str(segment["index"] + 1), color=teal, ha="center", fontsize=10)
sx.axvline(0, color="#976438", lw=1.5, ls="--", zorder=2)
people = np.array(a["event_xy"])
inside = np.array(a["eligible"], dtype=bool)
if len(people):
    sx.scatter(people[~inside, 0] - face, people[~inside, 1], s=43, facecolors="white",
               edgecolors="#bd613b", linewidths=1.4, zorder=5)
    sx.scatter(people[inside, 0] - face, people[inside, 1], s=45, color="#bd613b", zorder=5)
sx.text(390, 273, "06轨顺内缘", ha="center", fontsize=11, color=dark)
sx.text(391, 15, "06运顺内缘", ha="center", fontsize=11, color=dark)
sx.set(xlim=(-23, 520), ylim=(-59, 322), xlabel="相对回采线的推进方向距离 / m", ylabel="横向位置 / m")
sx.set_title("2023 年 6 月 9 日巷道投影示例", loc="left", fontsize=15, color=dark)
sx.grid(axis="y", color="#E6ECF0", zorder=0)
sx.legend(handles=[Patch(facecolor=teal, label="选中区段"), Patch(facecolor=blue, label="其他候选段")],
          loc="upper center", bbox_to_anchor=(0.50, -0.24), ncol=2, frameon=False, fontsize=10)
sx.text(0.015, 0.03, "橙点为目录落点，空心点在本任务范围外", fontsize=9, transform=sx.transAxes,
        color="#536579")

primary = np.array([r["half_width_m"] == 50 for r in result["summary"]])
pairs = [r["methods"][0] for r in result["summary"]]
h = np.array([q["hits"] for q in pairs])
n = np.array([q["eligible"] for q in pairs])
ordinate = np.arange(len(h))
sy.bar(ordinate, n, color="#E3EBEF", width=0.53, edgecolor="none")
sy.bar(ordinate, h, color=np.where(primary, teal, "#81AFB5"), width=0.53, edgecolor="none")
for i, (k, count) in enumerate(zip(h, n, strict=True)):
    sy.text(i, count + 0.65, f"{k}/{count}", ha="center", fontsize=13, weight="bold", color=dark)
sy.set_xticks(ordinate, ["±25 m", "±50 m", "±100 m"])
sy.set_ylabel("目录事件数")
sy.set_title("三种排序的命中数完全相同", loc="left", fontsize=15, color=dark)
sy.set_ylim(0, 27)
sy.set_axisbelow(True)
sy.grid(axis="y", color="#E6ECF0")
sy.set_xlabel("巷道边缘的水平分析宽度")
same = next(r["identical_selected_sets_all_three_days"] for r in result["summary"] if r["half_width_m"] == 50)
sy.text(0.5, -0.22, f"主尺度 ±50 m 下，三种方法有 {same}/254 日选区一致",
        transform=sy.transAxes, ha="center", fontsize=10, color="#536579")
fig.text(0.076, 0.06, "比较逐震参考场、三视图校正场和距回采线最近规则。回采线采用 D−2 资料，巷道采用 CAD 内缘平面参照。",
         fontsize=10, color="#536579")
fig.savefig(HERE / "6306_巷道等长度对照.png", dpi=175, facecolor="white")



