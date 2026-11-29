"""Plot the exploratory half-weight vertical refinement with the XY marginal fixed."""

from pathlib import Path

import numpy as np
import pandas as pd

from report_loo import COLORS, FACES, HERE, METRICS, estimate, plot_setup


PROFILE = "tri_xy_half"
COMPARATORS = {"xy_only": "相对XY加权混合", "reference_3d": "相对逐震三维参考场"}
SCOPES = {
    "assessment": ("整面留一", FACES),
    "assessment_archive_forward": ("按档案时间向前验证", ("1208", "7303", "7304")),
}


def read_results():
    results = {}
    for folder, (_, faces) in SCOPES.items():
        table = pd.read_csv(HERE / folder / "paired_14d.csv", dtype={"site": str})
        outcome = table.loc[
            table.unit.eq("event") & table.comparison.eq(PROFILE)
            & table.reference.isin(COMPARATORS) & table.metric.isin(METRICS)
        ].set_index(["reference", "site", "metric"]).sort_index()
        desired = pd.MultiIndex.from_product([list(COMPARATORS), faces, list(METRICS)], names=outcome.index.names)
        pd.testing.assert_index_equal(outcome.index.sort_values(), desired.sort_values())
        checks = [outcome.loc["xy_only", site, "xy_nll"] for site in faces]
        np.testing.assert_allclose([v.delta for v in checks], 0, atol=2e-6)
        results[folder] = outcome
    return results


def interval_axis(results, reference):
    raw = np.concatenate([t.loc[reference][["delta", "q025", "q975"]].to_numpy().ravel() for t in results.values()])
    low, high = min(np.nanmin(raw), 0), max(np.nanmax(raw), 0)
    padding = max(.015, (high - low) * .13)
    return low - padding, high + padding


def draw(results, destination):
    from matplotlib.lines import Line2D

    plt = plot_setup()
    fig = plt.figure(figsize=(12.0, 8.55), layout="constrained")
    design = fig.add_gridspec(3, 2, height_ratios=[.16, 1.25, 1])
    legend = fig.add_subplot(design[0, :])
    legend.set_axis_off()
    fig.suptitle("锁定平面风险图后的三视图垂向修正\n逐震位置评分的探索性对照",
                 fontsize=15, fontweight="bold")
    handles = [Line2D([], [], marker="o", color=c, markersize=4, lw=1.3, label=metric)
               for c, metric in zip(COLORS, METRICS.values(), strict=True)]
    handles.append(Line2D([], [], marker="s", markerfacecolor="white", markeredgecolor="#207872",
                          color="none", markersize=4, label="XY固定，舍入差异按零绘示"))
    legend.legend(handles=handles, loc="center", ncol=5, frameon=False, fontsize=9)
    fig.get_layout_engine().set(h_pad=.08, w_pad=.10, hspace=.05)
    for i, (folder, (scope, faces)) in enumerate(SCOPES.items()):
        block = results[folder]
        mid = np.arange(len(faces))[::-1] * 1.10
        offsets = np.array([.33, .11, -.11, -.33])
        for j, (arm, name) in enumerate(COMPARATORS.items()):
            ax = fig.add_subplot(design[i + 1, j])
            low, high = interval_axis(results, arm)
            ax.axvspan(low, 0, facecolor="#eff6f3", zorder=-3)
            ax.axvline(0, color="#697480", lw=.95, zorder=0)
            for y in mid[:-1] - .55:
                ax.axhline(y, color="#e0e8e9", lw=.6)
            for site, center in zip(faces, mid, strict=True):
                for metric, y, color in zip(METRICS, center + offsets, COLORS, strict=True):
                    result = block.loc[arm, site, metric]
                    if arm == "xy_only" and metric == "xy_nll":
                        ax.scatter(0, y, marker="s", facecolors="white", edgecolors=color, s=17, linewidth=.9, zorder=3)
                        continue
                    if np.isfinite([result.q025, result.q975]).all():
                        ax.hlines(y, result.q025, result.q975, color=color, linewidth=1.45, zorder=2)
                    ax.scatter(result.delta, y, color=color, s=21, zorder=3)
            n = [int(block.loc[(arm, site, "xyz_nll"), "n"]) for site in faces]
            ax.set(title=f"{scope} · {name}", xlabel="每震 NLL 差值　← 垂向修正方案较低",
                   ylim=(-.52, mid[0] + .52), xlim=(low, high))
            ax.set_yticks(mid, [f"{site}（{events}起）" for site, events in zip(faces, n, strict=True)])
            ax.tick_params(axis="y", length=0, labelleft=not j)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="x", alpha=.21)
    fig.supxlabel("平面概率始终与XY模型相同，垂向按1:1合成。线段是14日历日成块配对95%区间。\n"
                  "向前验证只用早于目标首个评分日14天的供体记录。两个对照列使用不同横轴范围。",
                  fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(destination.with_suffix("." + ext), dpi=175, bbox_inches="tight")
    plt.close(fig)


def notes(results, out):
    lines = [
        "# 固定平面概率后的三视图垂向对照",
        "",
        "在相同的XY位置概率下，把XY模型和三视图模型给出的条件高程分布等权混合。"
        "该对照在第一轮结果之后提出，定位为探索性分析。预测使用供体训练结果及事先固定的0.5权重。",
        "",
        "| 验证 | 留出面 | 对照 | XYZ 每震 NLL 差及区间 | XY | XZ | YZ |",
        "|---|---|---|---|---|---|---|",
    ]
    for folder, (scope, faces) in SCOPES.items():
        table = results[folder]
        for site in faces:
            for arm, comparison in COMPARATORS.items():
                fields = [estimate(table.loc[arm, site, metric]) for metric in METRICS]
                if arm == "xy_only":
                    fields[1] = "固定为0"
                lines.append(f"| {scope} | {site} | {comparison.removeprefix('相对')} | " + " | ".join(fields) + " |")
    lines.extend([
        "",
        "差值为固定XY的三视图垂向方案减对应模型，负值表示位置评分较好。"
        "区间按14日历日成块配对重采样，未对多组比较校正。",
        "",
        "[同面双协议对照图](锁定XY的四投影评分.png) · [整面留一配对表](paired_14d.csv) · "
        "[档案向前配对表](../assessment_archive_forward/paired_14d.csv)",
        "",
    ])
    (out / "锁定XY的四投影评分.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    results = read_results()
    out = HERE / "assessment"
    draw(results, out / "锁定XY的四投影评分")
    notes(results, out)
    print(f"Wrote separate fixed-XY figures and paired evidence to {out}", flush=True)


if __name__ == "__main__":
    main()
