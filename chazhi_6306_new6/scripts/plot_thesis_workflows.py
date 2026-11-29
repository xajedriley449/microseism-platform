"""Generate the thesis workflow and model diagrams as print-ready figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1] / "results/new6_thesis_workflow_v1"
BLUE, NAVY, LINE, GREEN = "#e9f0f7", "#22364a", "#6a8095", "#eaf4ef"


def setup(height):
    font = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": font.get_name(), "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.05, height))
    fig.subplots_adjust(0.01, 0.015, 0.99, 0.985)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def box(ax, center_x, center_y, width, height, heading, detail, color=BLUE):
    ax.add_patch(FancyBboxPatch(
        (center_x - width / 2, center_y - height / 2), width, height,
        boxstyle="round,pad=0.008,rounding_size=0.018", linewidth=0.65,
        edgecolor="#b9c7d1", facecolor=color,
    ))
    ax.text(center_x, center_y + 0.022, heading, ha="center", va="bottom",
            color=NAVY, weight="bold", size=9.4)
    ax.text(center_x, center_y - 0.012, detail, ha="center", va="top",
            linespacing=1.23, color=NAVY, size=8.0)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", linewidth=0.9, mutation_scale=9,
        color=LINE, shrinkA=0, shrinkB=0,
    ))


def split(ax, top, middle, branches, bottom):
    ax.plot([0.5, 0.5], [top, middle], color=LINE, lw=0.8)
    ax.plot([min(branches), max(branches)], [middle, middle], color=LINE, lw=0.8)
    for x in branches:
        arrow(ax, (x, middle), (x, bottom))


def merge(ax, branches, top, middle, bottom):
    for x in branches:
        ax.plot([x, x], [top, middle], color=LINE, lw=0.8)
    ax.plot([min(branches), max(branches)], [middle, middle], color=LINE, lw=0.8)
    arrow(ax, (0.5, middle), (0.5, bottom))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", facecolor="white")
    fig.savefig(OUT / f"{name}.png", dpi=410, facecolor="white")
    plt.close(fig)


def research_route():
    fig, ax = setup(4.22)
    box(ax, 0.5, 0.905, 0.94, 0.14, "统一工程坐标与预测样本",
        "微震目录、工程图与进尺、钻孔层序 → 九日历史与次日体素计数")
    arrow(ax, (0.5, 0.826), (0.5, 0.778))
    box(ax, 0.5, 0.7, 0.94, 0.14, "先检验单视图定位",
        "平面看采动条件，剖面看历史高度与参考层位")
    split(ax, 0.622, 0.586, (0.25, 0.75), 0.554)
    box(ax, 0.25, 0.48, 0.435, 0.138, "空间分配 p", "融合平面与两个剖面\n按事件检验覆盖率和距离")
    box(ax, 0.75, 0.48, 0.435, 0.138, "日预计次数 μ", "由近期活动与长记忆估计\n按全部日期评价并校准")
    merge(ax, (0.25, 0.75), 0.403, 0.374, 0.338)
    box(ax, 0.5, 0.265, 0.94, 0.13, "输出次日期望计数场",
        "体素预计次数 λ = μp，三个视图可核对同一日总量", GREEN)
    arrow(ax, (0.5, 0.192), (0.5, 0.145))
    box(ax, 0.5, 0.075, 0.94, 0.12, "软件回放与工程案例",
        "东滩 6306 主模型应用 · 石拉乌素 1208 方法复现和软件适配")
    save(fig, "fig_1_1_research_route")


def main_model():
    fig, ax = setup(4.28)
    titles = ("工作面平面 XY", "沿推进剖面 XZ", "横向剖面 YZ")
    branches = (0.167, 0.5, 0.833)
    for x, title in zip(branches, titles):
        box(ax, x, 0.907, 0.302, 0.143, title, "9 天 × 2 能级组")
        arrow(ax, (x, 0.827), (x, 0.777))
        box(ax, x, 0.694, 0.302, 0.148, "ConvGRU 编码", "结合采动条件\n压缩为 8 通道")
    merge(ax, branches, 0.611, 0.575, 0.543)
    box(ax, 0.5, 0.455, 0.94, 0.155, "同一体素按三个位置取特征",
        "(x, y)、(x, z)、(y, z) 各取 8 项，再接入 16 项参考层序与 3 项坐标")
    arrow(ax, (0.5, 0.369), (0.5, 0.321))
    box(ax, 0.5, 0.246, 0.94, 0.13, "各体素共用一个解码器",
        "43 → 32 → 16 → 1 得分，按实际体积加权并统一归一化")
    arrow(ax, (0.5, 0.173), (0.5, 0.127))
    box(ax, 0.5, 0.065, 0.94, 0.107, "次日三维空间概率 p", "乘当日 μ 得到计数场 λ", GREEN)
    save(fig, "fig_4_4_model_structure")


def software_workflow():
    fig, ax = setup(3.12)
    box(ax, 0.5, 0.90, 0.94, 0.17, "按工作面与日期导出离线结果",
        "从冻结模型取得 μ 和三维场，同时记录网格、版本及实测事件标识")
    arrow(ax, (0.5, 0.806), (0.5, 0.738))
    box(ax, 0.5, 0.65, 0.94, 0.16, "按同一份三维场准备回放数据",
        "沿三个方向求和并检查总量 · 按实际体积排序并保存事件命中与距离")
    split(ax, 0.562, 0.507, (0.25, 0.75), 0.46)
    box(ax, 0.25, 0.367, 0.435, 0.17, "东滩 6306", "2023 年 6 月 9 日\nHM × 三平面 ConvGRU")
    box(ax, 0.75, 0.367, 0.435, 0.17, "石拉乌素 1208", "2023 年 4 月 1 日\nH0 × 本地三视图模型")
    merge(ax, (0.25, 0.75), 0.273, 0.226, 0.17)
    box(ax, 0.5, 0.09, 0.94, 0.14, "同一回放页面",
        "选日期和体积预算 → 看三投影 → 逐条核对真实震源", GREEN)
    save(fig, "fig_5_1_replay_workflow")



def convgru_step():
    fig, ax = setup(3.5)
    box(ax, 0.5, 0.92, 0.94, 0.13, "读入当天图与上一天记忆",
        "当前特征 $X_t$ 与旧状态 $H_{t-1}$ 沿通道拼接")
    split(ax, 0.847, 0.802, (0.25, 0.75), 0.765)
    box(ax, 0.25, 0.674, 0.435, 0.17, "重置门 $r_t$", "保留构造候选状态所需的旧信息")
    box(ax, 0.75, 0.674, 0.435, 0.17, "更新门 $z_t$", "为新候选状态分配权重")
    arrow(ax, (0.25, 0.581), (0.25, 0.514))
    box(ax, 0.25, 0.419, 0.435, 0.172, "候选状态 $\widetilde H_t$",
        "合并当前帧与筛选后的旧状态\n卷积后经 tanh 得到候选状态")
    ax.plot([0.75, 0.75], [0.581, 0.289], color=LINE, lw=0.8)
    ax.plot([0.25, 0.25], [0.324, 0.289], color=LINE, lw=0.8)
    ax.plot([0.25, 0.75], [0.289, 0.289], color=LINE, lw=0.8)
    arrow(ax, (0.5, 0.289), (0.5, 0.232))
    box(ax, 0.5, 0.138, 0.94, 0.17, "更新当前记忆",
        "$H_t = (1-z_t) \odot H_{t-1} + z_t \odot \widetilde H_t$\n按自然日重复九次，取末状态", GREEN)
    save(fig, "fig_4_3_convgru_step")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    research_route()
    convgru_step()
    main_model()
    software_workflow()



