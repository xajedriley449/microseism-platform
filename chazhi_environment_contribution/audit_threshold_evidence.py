"""Count fixed-cohort energy exceedances and plot the study thresholds."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site

OUT = HERE / "results_mixed" / "threshold_evidence"
LEVELS = (1000, 3000, 4000, 5000, 6000, 7500, 8000, 10000)
PHASES = ("train", "validation", "evaluation")
COLORS = {"6306": "#254e90", "1208": "#127b83", "7303": "#b34b18", "7304": "#844d9e"}
MINES = {"6306": "东滩", "1208": "石拉乌素", "7303": "赵楼", "7304": "赵楼"}


def audit():
    entries, curves = [], {}
    for name, selected in THRESHOLDS.items():
        site = load_site(name, selected, zhaolou_local=True)
        events = site.events[site.events.energy_j.gt(0)]
        curves[name] = events.energy_j.to_numpy()
        cohorts = [("in_domain_catalogue", events, None)]
        for phase in PHASES:
            days = site.days.loc[site.days.split.eq(phase), "day"]
            cohorts.append((phase, events[events.day.isin(days)], len(days)))
        for phase, cohort, days in cohorts:
            for lower in LEVELS:
                target = cohort[cohort.energy_j.ge(lower)]
                entries.append({"site": name, "threshold_j": lower, "study_threshold_j": selected, "phase": phase,
                                "scored_days": days, "positive_days": target.day.nunique(),
                                "target_events": len(target), "catalogue_events": len(cohort),
                                "target_percent": 100 * len(target) / len(cohort), "exactly_at_threshold":
                                int(cohort.energy_j.eq(lower).sum()), "catalogue_q95_j": cohort.energy_j.quantile(.95)})
    table = pd.DataFrame(entries)
    legacy = pd.read_csv(HERE / "results_5000" / "样本与时间划分.csv", dtype={"site": str})
    verification = table.merge(legacy, on=["site", "threshold_j", "phase"], suffixes=("", "_old"), validate="one_to_one")
    assert len(verification) == len(legacy)
    for key in ("target_events", "positive_days"):
        np.testing.assert_array_equal(verification[key], verification[f"{key}_old"])
    np.testing.assert_array_equal(verification.catalogue_events, verification.all_catalogue_events)
    return table, curves


def plot(table, curves):
    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "text.color": "#192838", "font.size": 11.5})
    figure, (distribution, support) = plt.subplots(1, 2, figsize=(12.8, 5.9), gridspec_kw={"width_ratios": [1.12, 1]})
    figure.subplots_adjust(left=.083, right=.97, bottom=.173, top=.79, wspace=.26)
    figure.text(.083, .924, "四个工作面的能量上尾与阈值样本支持", fontsize=22, fontweight="bold")
    figure.text(.083, .865, "研究阈值为东滩 6306、石拉乌素 1208 的 10 kJ 与赵楼两面的 5 kJ", color="#475868")
    distribution.set_title("固定研究域内的实测能量上尾", loc="left", pad=10, fontweight="bold")
    for site, energy in curves.items():
        levels = np.sort(energy / 1000.0)
        survival = 100 * np.arange(len(levels), 0, -1) / len(levels)
        line, = distribution.step(levels, survival, where="pre", color=COLORS[site], lw=2.0,
                                  label=f"{MINES[site]} {site}")
        index = np.searchsorted(levels, THRESHOLDS[site] / 1000.0)
        distribution.scatter(THRESHOLDS[site] / 1000.0, survival[index], s=38, color=line.get_color(),
                             linewidth=.8, edgecolor="white", zorder=4)
    for threshold in (5, 10):
        distribution.axvline(threshold, color="#74818a", linestyle=(0, (3, 3)), linewidth=1)
    distribution.set(xscale="log", yscale="log", xlim=(.5, 130), ylim=(.012, 100),
                     xlabel="单次事件能量下限（kJ）", ylabel="达到该能量的目录事件比例")
    distribution.set_xticks([.5, 1, 2, 5, 10, 20, 50, 100], [.5, 1, 2, 5, 10, 20, 50, 100])
    distribution.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
    distribution.legend(loc="lower left", ncol=2, frameon=False, fontsize=10, columnspacing=1.0)
    support.set_title("赵楼两面在不同阈值下的目标事件数", loc="left", pad=10, fontweight="bold")
    thresholds = (4, 5, 6, 8, 10)
    rows = table[table.threshold_j.isin([1000 * x for x in thresholds])]
    support.axvline(5, color="#74818a", linestyle=(0, (3, 3)), linewidth=1, zorder=1)
    for site in ("7303", "7304"):
        for phase, name, style in (("validation", "验证", "--"), ("evaluation", "留后", "-")):
            values = rows[rows.site.eq(site) & rows.phase.eq(phase)].target_events
            support.plot(thresholds, values, marker="o", linestyle=style, color=COLORS[site], linewidth=1.8,
                         label=f"{site} {name}", markersize=4.6)
    support.set(xlabel="候选能量下限（kJ）", ylabel="达标事件数（件）", ylim=(-5, 179))
    support.set_xticks(thresholds)
    support.legend(frameon=False, fontsize=10, ncol=2, loc="upper right")
    for axis in (distribution, support):
        axis.grid(axis="y", color="#e2e8ed", linewidth=.75)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#9aa7b0")
    figure.text(.083, .055, "左图以各面域内有效目录条目为分母，圆点对应各面研究阈值。右图沿用原日期划分。",
                color="#475868", fontsize=10)
    figure.savefig(OUT / "能量分布与阈值样本支持.png", dpi=220, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    frame, distributions = audit()
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "分阈值目录统计.csv", index=False, encoding="utf-8-sig")
    plot(frame, distributions)
