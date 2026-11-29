"""Build the route geometry and matched-coverage figures from archived 6306/1208 runs."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from shapely.ops import substring

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1] / "experiment_v3/road"
sys.path.insert(0, str(EXPERIMENT))
import continuous_review as review

NAVY = "#143657"
MUTED = "#54687D"
BLUE = "#0069A9"
TEAL = "#187C73"
GOLD = "#96651D"
PALE_BLUE = "#EAF3F9"
PALE_TEAL = "#E9F5F2"
PALE_GOLD = "#FBF4E6"
GRID = "#DCE6EF"
LIGHT = "#A4B8C9"


def fonts():
    font_dir = Path("C:/Windows/Fonts")
    for file in ("msyh.ttc", "msyhbd.ttc"):
        fontManager.addfont(str(font_dir / file))
    return (FontProperties(fname=font_dir / "msyh.ttc"),
            FontProperties(fname=font_dir / "msyhbd.ttc"))


FONT, BOLD = fonts()
plt.rcParams.update({"font.family": FONT.get_name(), "axes.unicode_minus": False,
                     "savefig.facecolor": "white", "figure.facecolor": "white"})


def word(fig, left, y, label, size, color=NAVY, bold=False, **kwargs):
    fig.text(left, y, label, fontsize=size, color=color, va="center",
             fontproperties=BOLD if bold else FONT, **kwargs)


def note_box(fig, xy, w, h, text, fill, color=NAVY):
    fig.add_artist(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.016",
                                  facecolor=fill, edgecolor="none", transform=fig.transFigure))
    word(fig, xy[0] + 0.021, xy[1] + h / 2, text, 12, color, True)


def panel(title, context):
    fig = plt.figure(figsize=(9.15, 5.85), dpi=210)
    word(fig, 0.075, 0.919, title, 25, bold=True)
    word(fig, 0.076, 0.846, context, 14, MUTED)
    return fig


def save(fig, name):
    fig.savefig(HERE / name, dpi=210)
    plt.close(fig)


def example():
    model = json.loads((EXPERIMENT / "locked.json").read_text(encoding="utf-8"))
    roads, _, _ = review.old.original.read_road_edges()
    fields, events = review.archive("evaluation")
    forecast = review.generate(roads, fields, events, np.array(model["prior100"]), np.array(model["prior25"]))
    k250, k275 = 250 // review.STEP - 1, 275 // review.STEP - 1
    for day in forecast:
        fine = day["curves"]["fine_robust"]
        sid = day["obs_side"]
        displacement = day["obs_s"] - day["starts"][sid]
        gained = ((day["obs_dist"] <= 50) & (day["obs_x"] >= day["face"]) &
                  (displacement >= fine[k250, sid]) & (displacement < fine[k275, sid]))
        if gained.any() and (fine[k275] > 0).all():
            j = np.flatnonzero(gained)[0]
            events_on_day = events.loc[events.date.eq(day["date"])].sort_values("event_id")
            y = events_on_day.iloc[j].local_y_m
            return roads, day, (float(day["obs_x"][j]), float(y)), int(sid[j])
    raise ValueError("The frozen replay has no readable case showing the 250–275 m interval")


def artwork_geometry():
    roads, day, target, target_side = example()
    allocation = day["curves"]["fine_robust"][275 // review.STEP - 1]
    x0 = day["face"]
    date = str(day["date"])
    fig = panel("从煤壁交点向前连续复核", f"6306｜{date} 历史回放｜两侧各给一个前伸距离")
    ax = fig.add_axes([0.145, 0.20, 0.77, 0.58])
    ax.set_xlim(-24, 318)
    ax.set_ylim(-56, 355)
    ax.axvspan(-24, 0, color="#F1F5F8", zorder=0)
    ax.axvline(0, color=GOLD, dashes=(5, 4), lw=1.7, zorder=2)
    y0s = [road.interpolate(start).y for road, start in zip(roads, day["starts"], strict=True)]
    y_bottom = min(y0s)
    ax.text(3, 339, "D−2 煤壁", fontsize=13, fontproperties=BOLD, color=GOLD, zorder=5)
    ax.add_patch(FancyArrowPatch((125, 338), (211, 338), arrowstyle="-|>", mutation_scale=15,
                                 lw=1.6, color=MUTED))
    ax.text(218, 338, "前伸方向", fontsize=12, color=MUTED, va="center")
    labels = ("06 运顺", "06 轨顺")
    for i, (road, start, length, y) in enumerate(zip(roads, day["starts"], allocation, y0s, strict=True)):
        base = substring(road, max(start - 25.0, 0), min(start + 325, road.length))
        ax.plot(np.array(base.xy[0]) - x0, base.xy[1], color=LIGHT, linewidth=3, solid_capstyle="round", zorder=2)
        chosen = substring(road, start, start + length)
        ax.plot(np.array(chosen.xy[0]) - x0, chosen.xy[1], color=BLUE, linewidth=7,
                solid_capstyle="butt", zorder=4)
        ax.scatter([chosen.xy[0][0] - x0], [chosen.xy[1][0]], s=94, linewidths=1.7, edgecolors=BLUE,
                   facecolors="white", zorder=6)
        ax.scatter([chosen.xy[0][-1] - x0], [chosen.xy[1][-1]], s=62, marker="s", color=BLUE, zorder=6)
        tag_offset = 29 if y == y_bottom else -32
        ax.text(8, y + tag_offset, labels[i], color=NAVY, fontsize=13, va="center",
                fontproperties=BOLD, zorder=5)
        ax.text(max((chosen.xy[0][-1] - x0) / 2, 52), y + (61 if y == y_bottom else -62), f"{int(length)} m",
                fontsize=20, color=BLUE, ha="center", va="center", fontproperties=BOLD, zorder=5)
    ex, ey = target[0] - x0, target[1]
    oty = -46 if target_side == int(np.argmax(y0s)) else 34
    otx = ex + 81 if ex < 220 else ex - 55
    ax.scatter([ex], [ey], color=TEAL, edgecolors="white", linewidths=1.5, s=88, zorder=8)
    ax.annotate("目录事件水平落点", (ex, ey), (otx, oty + ey),
                color=TEAL, fontsize=12.5, fontproperties=BOLD,
                va="center", ha="center", arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 1.4}, zorder=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([0, 75, 150, 225, 300], ["0", "75", "150", "225", "300 m"], fontsize=11, color=MUTED)
    ax.tick_params(axis="x", length=4, color=LIGHT)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_visible(True)
    word(fig, 0.527, 0.132, "相对煤壁的推进方向坐标", 11.5, MUTED, ha="center")
    note_box(fig, (0.071, 0.026), 0.858, 0.068,
             f"两侧单程总长  {int(allocation[0])} + {int(allocation[1])} = 275 m   ｜   路线长度按 CAD 弧长计量",
             PALE_BLUE)
    save(fig, "6306_连续顺槽路线示意.png")


def artwork_curve():
    result = json.loads((EXPERIMENT / "results.json").read_text(encoding="utf-8"))
    section = next(row for row in result["scenarios"] if row["half_width_m"] == 50 and row["face_shift_m"] == 0.0)
    curve = section["curves"]["fine_robust"]
    coarse = [row for row in section["results"] if row["method"] == "coarse_history"]
    assert curve["targets"] == 17
    p275 = curve["hits"][curve["budgets_m"].index(275)]
    p300 = next(row["hits"] for row in coarse if row["budget_m"] == 300)
    assert p275 == p300 == 17
    fig = panel("连续路线里程与事件覆盖", "6306｜254 日、137 件万焦目录｜顺槽 ±50 m 内 17 件")
    ax = fig.add_axes([0.103, 0.273, 0.845, 0.473])
    ax.set_xlim(0, 414)
    ax.set_ylim(0, 19.3)
    ax.set_xticks([0, 100, 200, 275, 300, 400], ["0", "100", "200", "275", "300", "400"],
                  fontsize=11.5, color=MUTED)
    ax.set_yticks([0, 5, 10, 15, 17], ["0", "5", "10", "15", "17"], fontsize=11.5, color=MUTED)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    for ridge in ("top", "right"):
        ax.spines[ridge].set_visible(False)
    for ridge in ("bottom", "left"):
        ax.spines[ridge].set_color(LIGHT)
    ax.axvspan(275, 300, color=PALE_TEAL, zorder=0)
    ax.step([0, *curve["budgets_m"]], [0, *curve["hits"]], where="post", color=TEAL, lw=2.8, zorder=4)
    ax.step([0, *[row["budget_m"] for row in coarse]], [0, *[row["hits"] for row in coarse]], where="post",
            color=GOLD, lw=2.1, ls=(0, (4, 3)), zorder=3)
    ax.scatter([row["budget_m"] for row in coarse], [row["hits"] for row in coarse], marker="s",
               color=GOLD, s=37, zorder=5)
    ax.scatter([275], [p275], color=TEAL, s=72, edgecolors="white", linewidth=1.3, zorder=7)
    ax.scatter([300], [p300], facecolors="white", edgecolors=GOLD, s=58, linewidth=1.5, marker="s", zorder=6)
    ax.annotate("275 m   17/17", xy=(275, 17), xytext=(180, 17.6), fontsize=12.5, fontproperties=BOLD, color=TEAL,
                bbox=dict(fc="white", ec="none", pad=2.2),
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=1.05), va="center", zorder=8)
    ax.annotate("300 m   17/17", xy=(300, 17), xytext=(316, 14.1), fontsize=12.5, fontproperties=BOLD, color=GOLD,
                bbox=dict(fc="white", ec="none", pad=2.2),
                arrowprops=dict(arrowstyle="-", color=GOLD, lw=1.05), va="center", zorder=8)
    word(fig, 0.091, 0.79, "覆盖事件（件）", 11.5, MUTED)
    word(fig, 0.52, 0.179, "每日两侧连续复核总长（m）", 12, MUTED, ha="center")
    items = [Line2D([0], [0], color=TEAL, lw=2.8, label="25 m 历史率与三视图融合"),
             Line2D([0], [0], color=GOLD, lw=2.1, ls=(0, (4, 3)), label="整 100 m 历史率")]
    fig.legend(handles=items, loc="center", bbox_to_anchor=(0.56, 0.793), ncol=2, frameon=False,
               fontsize=11.8, handlelength=2.65, labelcolor=NAVY)
    note_box(fig, (0.071, 0.059), 0.858, 0.066,
             "同覆盖少 25 m/日（8.33%）  ｜  17 件样本的额外漏覆单侧 95% 上界约 16.2%*", PALE_TEAL, TEAL)
    word(fig, 0.077, 0.026, "* 按事件独立计算。走廊放宽到 ±100 m 后，275 m 覆盖 21/23 件。", 10.8, MUTED)
    save(fig, "6306_复核里程覆盖曲线.png")


def artwork_1208():
    record = json.loads((EXPERIMENT / "1208_route_results.json").read_text(encoding="utf-8"))
    result = next(row for row in record["fixed_budgets"] if row["budget_m"] == 400)
    old = result["old_discrete"]
    assert old["days_above_budget"] == old["dates"] == 95
    fig = panel("1208 顺槽里程核算", "同一组既有评价日期｜旧离散选段与连续路线")
    ax = fig.add_axes([0.09, 0.247, 0.84, 0.50])
    ax.set_axis_off()
    ax.set_xlim(0, 650)
    ax.set_ylim(-0.6, 2.2)
    items = [(1.55, "原离散方案 · 名义选段", 400, LIGHT, "16/16 件"),
             (0.61, "走到原选段 · 加上前段", old["mean_m_per_day"], GOLD, "95/95 日超过 400 m"),
             (-0.30, "连续路线 · 225 m 档", 225, TEAL, "15/16 件")]
    for y, label, amount, color, note in items:
        ax.text(0, y + 0.31, label, color=NAVY, fontsize=14, fontproperties=BOLD, va="center")
        ax.plot([0, amount], [y, y], color=color, lw=14, solid_capstyle="butt")
        ax.text(amount + 15, y, f"{amount:.2f} m" if amount % 1 else f"{amount:.0f} m",
                color=NAVY, fontsize=15, va="center", fontproperties=BOLD)
        ax.text(640, y + 0.31, note, color=MUTED, fontsize=11.5, va="center", ha="right")
    note_box(fig, (0.08, 0.055), 0.835, 0.079,
             "按两侧 CAD 路线单程累加。225 m 与连续路线 400 m 均覆盖 15/16 件。", PALE_BLUE)
    save(fig, "1208_顺槽里程核算.png")


if __name__ == "__main__":
    artwork_geometry()
    artwork_curve()
    artwork_1208()
