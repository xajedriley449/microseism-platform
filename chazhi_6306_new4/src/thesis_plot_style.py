"""new3论文静态图的集中样式与通用投影绘图工具。

学校论文模板尚未提供；宽度、字体和字号集中于此，后续可一次调整。
本模块只控制展示，不修改模型数值、概率、掩膜或研究域。
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

CM = 1 / 2.54
FULL_WIDTH_CM = 15.8
FONT_CANDIDATES = ("Microsoft YaHei", "SimHei", "DejaVu Sans")
PREDICTION_CMAP = "Blues"
HIT_CMAP = ListedColormap(("#eeeeee", "#2b6cb0"), name="gray_blue_hit")
MODEL_COLORS = {"direct_xyz": "#2b6cb0", "encoder3d_xyz": "#dd6b20"}


def configure_thesis_style():
    """配置白底、可嵌入字体和约9–11 pt的论文图字号。"""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": list(FONT_CANDIDATES),
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.transparent": False,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.use14corefonts": False,
        "lines.linewidth": 1.2,
    })
    return FONT_CANDIDATES[0]


def figure(width_cm=FULL_WIDTH_CM, height_cm=8.0, **kwargs):
    configure_thesis_style()
    return plt.subplots(figsize=(width_cm * CM, height_cm * CM), **kwargs)


def panel_label(ax, label):
    ax.text(0.01, 0.99, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=10, weight="bold", color="#222222",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .78, "pad": 1.2}, zorder=20)


def projection_labels(ax, projection):
    labels = {
        "XY": ("X坐标（m）", "Y坐标（m）"),
        "XZ": ("X坐标（m）", "Z坐标（m）"),
        "YZ": ("Y坐标（m）", "Z坐标（m）"),
    }
    ax.set_xlabel(labels[projection][0]); ax.set_ylabel(labels[projection][1])
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(direction="out", length=3, width=.7)


def event_handles():
    return [
        Line2D([], [], marker="o", ls="", mfc="none", mec="#e67e22", mew=1.2,
               markersize=5.5, label="C级原始事件"),
        Line2D([], [], marker="^", ls="", mfc="#d62728", mec="#4a1010", mew=.7,
               markersize=6, label="D级原始事件"),
    ]


def add_cd_events(ax, events, projection):
    """events为DomainData.events中的原始事件；使用原始XYZ，不移到格中心。"""
    for level, marker, face, edge, size in ((2, "o", "none", "#e67e22", 26),
                                             (3, "^", "#d62728", "#4a1010", 34)):
        q = [e for e in events if e[0] == level]
        if not q:
            continue
        if projection == "XY": a, b = [e[6] for e in q], [e[7] for e in q]
        elif projection == "XZ": a, b = [e[6] for e in q], [e[8] for e in q]
        else: a, b = [e[7] for e in q], [e[8] for e in q]
        ax.scatter(a, b, s=size, marker=marker, facecolors=face, edgecolors=edge,
                   linewidths=1.0, zorder=8, clip_on=True)


def draw_engineering_reference(ax, features):
    """工程轮廓只画细虚线，不作为边界或掩膜。"""
    for f in features:
        a = np.asarray(f["geometry"]["coordinates"][0], dtype=float)
        ax.plot(a[:, 0], a[:, 1], color="#555555", lw=.55, ls=(0, (3, 2)), alpha=.8,
                zorder=6, label="工程轮廓参考（非研究边界）")


def save_figure(fig, stem, dpi=600):
    """同时保存不透明高分辨率PNG和尽量矢量的PDF。"""
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, facecolor="white", edgecolor="white", transparent=False)
    fig.savefig(pdf, facecolor="white", edgecolor="white", transparent=False,
                metadata={"Creator": "new3 thesis_plot_style", "Subject": "static thesis preview"})
    return png, pdf


def projection_pair_figure(data, ze, projection, fields, methods, method_names, mus,
                           actual, events, output_stem, date, engineering_features=()):
    """绘制同一投影的两模型C+D lambda对照；两栏严格共用线性色标。"""
    configure_thesis_style()
    fig, axs = plt.subplots(1, 2, figsize=(FULL_WIDTH_CM * CM, 6.8 * CM),
                            layout="constrained", facecolor="white")
    vmax = max(float(np.max(fields[m])) for m in methods)
    edges = {"XY": (data.x_edges, data.y_edges), "XZ": (data.x_edges, ze),
             "YZ": (data.y_edges, ze)}[projection]
    images = []
    for j, (ax, method) in enumerate(zip(axs, methods)):
        im = ax.pcolormesh(*edges, fields[method], cmap=PREDICTION_CMAP, vmin=0, vmax=vmax,
                           shading="flat", rasterized=True)
        images.append(im); projection_labels(ax, projection); add_cd_events(ax, events, projection)
        if projection == "XY" and engineering_features:
            draw_engineering_reference(ax, engineering_features)
        ax.set_title(f"{method_names[method]}\n预测 μ(C+D)={mus[method]:.3f} 次")
        panel_label(ax, f"({chr(97+j)})")
    cbar = fig.colorbar(images[0], ax=axs, pad=.025, shrink=.92)
    cbar.set_label("期望次数（次/投影网格；预测期1日）")
    cbar.ax.ticklabel_format(style="sci", axis="y", scilimits=(-2, 2), useMathText=True)
    handles = event_handles()
    if projection == "XY" and engineering_features:
        handles.append(Line2D([], [], color="#555555", lw=.7, ls=(0, (3, 2)),
                              label="工程轮廓参考（非研究边界）"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    fig.suptitle(f"{date}  C+D次日期望次数：{projection}投影（实际C+D={actual}次）", fontsize=10.5)
    return (*save_figure(fig, output_stem), vmax)


def projection_triplet_figure(data, ze, projection, fields, methods, method_names, mus,
                              actual, events, output_stem, date, vmax,
                              engineering_features=()):
    """正式案例：同一投影三方法共用给定线性色标，事件使用原始XYZ。"""
    configure_thesis_style()
    fig, axs = plt.subplots(1, 3, figsize=(FULL_WIDTH_CM * CM, 6.4 * CM),
                            layout="constrained", facecolor="white")
    edges = {"XY": (data.x_edges, data.y_edges), "XZ": (data.x_edges, ze),
             "YZ": (data.y_edges, ze)}[projection]
    images=[]
    for j,(ax,method) in enumerate(zip(axs,methods)):
        im=ax.pcolormesh(*edges,fields[method],cmap=PREDICTION_CMAP,vmin=0,vmax=vmax,
                         shading="flat",rasterized=True)
        images.append(im);projection_labels(ax,projection);add_cd_events(ax,events,projection)
        if projection=="XY" and engineering_features:draw_engineering_reference(ax,engineering_features)
        ax.set_title(f"{method_names[method]}\nμ(C+D)={mus[method]:.3f} 次",fontsize=9)
        panel_label(ax,f"({chr(97+j)})")
    cb=fig.colorbar(images[0],ax=axs,pad=.02,shrink=.9)
    cb.set_label("期望次数（次/投影网格；预测期1日）")
    cb.ax.ticklabel_format(style="sci",axis="y",scilimits=(-2,2),useMathText=True)
    handles=event_handles()
    if projection=="XY" and engineering_features:
        handles.append(Line2D([],[],color="#555555",lw=.7,ls=(0,(3,2)),label="工程轮廓参考（非研究边界）"))
    fig.legend(handles=handles,loc="outside lower center",ncol=len(handles),frameon=False)
    fig.suptitle(f"目标日：{date}｜C+D次日期望次数 {projection}投影（实际{actual}次）",fontsize=10.5)
    return (*save_figure(fig,output_stem),vmax)
