"""Draw the spatial and count branches of the reproduced thesis model."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle


OUT = Path(__file__).resolve().parent
BLUE = "#245b76"
TEAL = "#337b71"
INK = "#243243"
ORANGE = "#ae653d"
FAINT = "#f3f7f9"
LINE = "#a9bac3"


def label(ax, x, y, value, size=12, weight="normal", color=INK, align="left"):
    ax.text(x, y, value, ha=align, va="center", size=size, weight=weight, color=color)


def block(ax, x, y, w, h, title, notes=(), color=BLUE):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=FAINT, edgecolor=LINE, linewidth=0.85, zorder=1))
    ax.add_patch(Rectangle((x, y), 0.045, h, color=color, linewidth=0, zorder=2))
    label(ax, x + 0.16, y + h - 0.24, title, 12.6, "bold", color)
    for i, item in enumerate(notes):
        label(ax, x + 0.16, y + h - 0.59 - i * 0.25, item, 10.35)


def arrow(ax, a, b, color=BLUE, style="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, linewidth=1.2,
                                 color=color, linestyle=style, shrinkA=0, shrinkB=0, zorder=4))


def plan(ax, x, y, title, colors):
    for j in range(4):
        for i in range(6):
            active = (i, j) in colors
            ax.add_patch(Rectangle((x + i * .142, y + j * .13), .142, .13,
                                   facecolor=TEAL if active else "#eef5f5", edgecolor="#d5e2e4", linewidth=.55))
    label(ax, x + .43, y - .15, title, 10.35, "bold", align="center")


def slab(ax, x, y, levels, color, radius=.22):
    for k in range(levels):
        z = y + k * .19
        for j in range(4):
            for i in range(6):
                a = x + i * radius + j * radius * .56
                b = z + j * radius * .39
                poly = [(a, b), (a + radius, b), (a + radius * 1.56, b + radius * .39),
                        (a + radius * .56, b + radius * .39)]
                filled = (i, j, k) in ((3, 1, 0), (2, 1, 1), (3, 1, 1), (3, 2, 1), (4, 2, 1), (3, 2, 2))
                ax.add_patch(Polygon(poly, closed=True, facecolor=color if filled else "#f0f6f7",
                                     edgecolor="#adc6cd", linewidth=.58, zorder=2 + k))


def main():
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(9.05, 6.75), dpi=300)
    fig.subplots_adjust(left=.022, right=.98, top=.98, bottom=.037)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8.4)
    ax.axis("off")

    block(ax, .10, 7.04, 3.33, 1.26, "逐震历史目录",
          (r"$t_i,x_i,y_i,z_i,E_i$", "起报前九天域内事件"))
    block(ax, 3.81, 7.04, 3.33, 1.26, "采动与地层参照",
          ("推进位置及相对距离", "体素高程与钻孔层位"), TEAL)
    block(ax, 7.56, 7.04, 3.33, 1.26, "日次数资料",
          ("按日汇总历史目录", "合法采动资料"), ORANGE)

    block(ax, .10, 4.63, 3.33, 1.60, "逐震三维参考场",
          ("按时间和能量汇集落点", "用工作面距离及高程重权", r"得到格质量 $p_0(v)$"))
    block(ax, 3.81, 4.63, 3.33, 1.60, "多视图历史编码", (), TEAL)
    plan(ax, 4.01, 5.01, "XY", {(1, 0), (2, 1), (3, 2), (4, 2)})
    plan(ax, 5.04, 5.01, "XZ", {(1, 0), (2, 0), (4, 2), (5, 2)})
    plan(ax, 6.07, 5.01, "YZ", {(1, 0), (2, 0), (3, 1), (3, 2)})
    block(ax, 7.56, 4.63, 3.33, 1.60, "日总次数预测",
          (r"输出 $\mu_d$，单位为次", "以日期为单位独立评价"), ORANGE)
    arrow(ax, (1.25, 7.03), (1.25, 6.25))
    arrow(ax, (5.52, 7.03), (5.52, 6.25), TEAL)
    arrow(ax, (9.21, 7.03), (9.21, 6.25), ORANGE)
    ax.plot([2.64, 2.64], [7.03, 6.65], color=BLUE, linewidth=1.05)
    ax.plot([2.64, 4.99], [6.65, 6.65], color=BLUE, linewidth=1.1)
    arrow(ax, (4.99, 6.65), (4.99, 6.25))
    ax.plot([4.36, 4.36], [7.03, 6.46], color=TEAL, linewidth=1.05, linestyle=":")
    ax.plot([4.36, 2.18], [6.46, 6.46], color=TEAL, linewidth=1.1, linestyle=":")
    arrow(ax, (2.18, 6.46), (2.18, 6.25), TEAL, ":")

    ax.add_patch(Rectangle((.10, 1.84), 7.04, 2.00, facecolor="#f8fbfb", edgecolor=LINE, linewidth=.9))
    label(ax, .28, 3.56, r"共同体素 $v=(x,y,z)$ 上的概率校正", 13.1, "bold", TEAL)
    label(ax, .28, 3.12, "6306", 11.8, "bold", BLUE)
    label(ax, 1.16, 3.12, "学习逐格对数概率修正", 10.7)
    label(ax, .28, 2.73, "1208", 11.8, "bold", BLUE)
    label(ax, 1.16, 2.73, "概率融合并约束关注区", 10.7)
    label(ax, .28, 2.17, r"在完整网格上归一化得到 $p_d(v)$", 10.6, color=TEAL)
    slab(ax, 5.16, 2.34, 3, TEAL, radius=.18)
    arrow(ax, (1.75, 4.63), (1.75, 3.87))
    arrow(ax, (5.42, 4.63), (5.42, 3.87), TEAL)

    block(ax, 7.56, 1.84, 3.33, 2.00, "三维期望计数",
          (r"$\lambda_d(v)=\mu_d p_d(v)$", "三幅投影来自同一计数场", "各体素之和为日预计量"), ORANGE)
    arrow(ax, (7.14, 2.87), (7.54, 2.87), TEAL)
    arrow(ax, (9.21, 4.63), (9.21, 3.87), ORANGE)
    ax.plot([.10, 10.89], [1.38, 1.38], color="#c8d5d9", lw=.7)
    label(ax, .12, .95, "蓝色为逐震目录资料，青色为工程条件与空间信息，橙色为日次数。", 10.1, color="#526670")
    label(ax, .12, .51, "格点与体素图形为示意，实际空间评价在原三维格网中完成。", 10.1, color="#526670")
    fig.savefig(OUT / "history_view_fusion.png", facecolor="white", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
