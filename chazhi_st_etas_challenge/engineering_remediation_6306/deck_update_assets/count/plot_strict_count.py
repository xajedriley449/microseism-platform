"""Plot the same-date strict 6306 count archive with explicit calendar breaks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import dates as mdates, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
SOURCE = PROJECT / "trained_optimization/results/count_forecasts.csv"
WINDOW = 14
INK, NAVY, ORANGE = "#15304D", "#315F8E", "#BC552B"
MUTED, GRID, MISSING = "#587086", "#D7E2EC", "#E9EBEE"
DETAIL = ("2023-06-01", "2023-06-30")


def load():
    source = pd.read_csv(SOURCE, dtype={"site": str})
    relevant = source[source.site.eq("6306") & source.cohort.eq("common")]
    route = relevant[relevant.method.eq("route3")].set_index("date", verify_integrity=True)
    history = relevant[relevant.method.eq("History9")].set_index("date", verify_integrity=True)
    route.index = pd.to_datetime(route.index)
    history.index = pd.to_datetime(history.index)
    route, history = route.sort_index(), history.sort_index()
    pd.testing.assert_index_equal(route.index, history.index)
    np.testing.assert_array_equal(route.n_cd, history.n_cd)
    assert len(route) == 254 and route.n_cd.sum() == 137
    np.testing.assert_allclose(route.mu.sum(), 118.56006514845109, atol=1e-10, rtol=0)
    return route, history


def gaps(finite):
    start, runs = None, []
    for day, known in finite.items():
        if not known and start is None:
            start = day
        if known and start is not None:
            runs.append((start, day - pd.Timedelta(days=1)))
            start = None
    assert start is None
    return runs


def style(ax, fam):
    ax.grid(axis="y", color=GRID, alpha=1, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color("#A5B6C7")
    ax.tick_params(length=3.0, pad=3.0, width=0.65, labelsize=11, color="#8195A9", labelcolor=INK)
    for item in ax.get_xticklabels() + ax.get_yticklabels():
        item.set_fontproperties(fam)
        item.set_fontsize(11)


def main():
    route, h9 = load()
    daily = route.reindex(pd.date_range(route.index[0], route.index[-1]))
    unknown = gaps(daily.n_cd.notna())
    smooth = daily[["n_cd", "mu"]].rolling(WINDOW, min_periods=WINDOW).sum()
    np.testing.assert_array_equal(smooth.n_cd.notna(), smooth.mu.notna())
    month = daily.loc[DETAIL[0]:DETAIL[1], ["n_cd", "mu"]].copy()
    assert len(month) == 30 and month.notna().all().all()

    normal, bold = Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/msyhbd.ttc")
    for path in (normal, bold):
        font_manager.fontManager.addfont(str(path))
    fam = font_manager.FontProperties(fname=normal)
    heavy = font_manager.FontProperties(fname=bold)
    matplotlib.rcParams.update({"font.family": fam.get_name(), "axes.unicode_minus": False, "font.size": 13})
    fig = plt.figure(figsize=(13.6, 7.15), facecolor="white", dpi=200)
    fig.text(0.062, 0.900, "6306  次日万焦级事件次数估计", fontproperties=heavy,
             fontsize=30, color=INK)
    fig.text(0.063, 0.839, "同一批 254 个有效目标日   ｜   目录记录 137 次   ｜   估计累计 118.56 次",
             fontproperties=fam, fontsize=15, color=MUTED)
    legends = [
        Line2D([0], [0], color=NAVY, lw=2.6, label="目录记录"),
        Line2D([0], [0], color=ORANGE, lw=2.4, label="Route3 估计"),
        Patch(facecolor=MISSING, edgecolor="#C8CDD3", label="未纳入评价")
    ]
    fig.legend(handles=legends, loc="center right", bbox_to_anchor=(0.954, 0.769), ncol=3, frameon=False,
               labelcolor=INK, prop=font_manager.FontProperties(fname=normal, size=12),
               columnspacing=1.25, handlelength=1.5, handletextpad=0.55)
    fig.text(0.063, 0.763, "全期趋势 · 连续 14 日累计", fontproperties=heavy, fontsize=17, color=INK)
    top = fig.add_axes([0.079, 0.465, 0.864, 0.263])
    top_dates = smooth.index
    for start, stop in unknown:
        top.axvspan(start - pd.Timedelta(hours=12), stop + pd.Timedelta(hours=12),
                   facecolor=MISSING, edgecolor="none", zorder=0)
    top.plot(top_dates, smooth.n_cd, color=NAVY, lw=2.5, label="目录记录", solid_capstyle="round")
    top.plot(top_dates, smooth.mu, color=ORANGE, lw=2.3, label="Route3 估计", solid_capstyle="round")
    top.axvspan(pd.Timestamp(DETAIL[0]), pd.Timestamp(DETAIL[1]), facecolor="#EAF2FD",
               edgecolor="none", alpha=0.58, zorder=-1)
    top.xaxis.set_major_locator(mdates.MonthLocator())
    top.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda value, _pos: f"{mdates.num2date(value).month}月"))
    top.yaxis.set_major_locator(MultipleLocator(5))
    top.set(ylim=(0, max(smooth.n_cd.max(), smooth.mu.max()) * 1.10),
            xlim=(top_dates.min() - pd.Timedelta(days=2), top_dates.max() + pd.Timedelta(days=2)))
    top.set_ylabel("次", fontproperties=fam, fontsize=13, color=MUTED, rotation=0, labelpad=13)
    style(top, fam)

    fig.text(0.063, 0.370, "6 月逐日示例", fontproperties=heavy, fontsize=17, color=INK)
    fig.text(0.940, 0.372, "6 月目录记录 30 次  ·  估计累计 22.90 次", ha="right",
             fontproperties=fam, fontsize=12, color=MUTED)
    bottom = fig.add_axes([0.079, 0.148, 0.864, 0.179])
    bottom.bar(month.index, month.n_cd, width=0.64, color=NAVY, alpha=0.87, zorder=3)
    bottom.plot(month.index, month.mu, color=ORANGE, lw=2.2, marker="o", markersize=4.0,
                markeredgecolor="white", markeredgewidth=0.55, zorder=4)
    ticks = month.index[np.r_[0, 4, 9, 14, 19, 24, 29]]
    bottom.set_xticks(ticks)
    bottom.set_xticklabels(["6/1", "6/5", "6/10", "6/15", "6/20", "6/25", "6/30"])
    bottom.yaxis.set_major_locator(MultipleLocator(1))
    bottom.set(ylim=(0, 3.37), xlim=(month.index[0] - pd.Timedelta(hours=19),
                                    month.index[-1] + pd.Timedelta(hours=19)))
    bottom.set_ylabel("次", fontproperties=fam, fontsize=13, color=MUTED, rotation=0, labelpad=13)
    style(bottom, fam)
    fig.add_artist(Line2D([0.063, 0.943], [0.085, 0.085], color=GRID, lw=0.8))
    fig.text(0.063, 0.045, "连续 14 日都有评价记录时才绘制累计曲线。逐日估计为期望次数，可为小数。",
             fontproperties=fam, fontsize=11, color=MUTED)
    output = OUT / "6306次日次数_全期与6月.png"
    fig.savefig(output)
    plt.close(fig)
    audit = {
        "source": str(SOURCE), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "archive_filters": {"site": "6306", "cohort": "common", "method": "route3"},
        "threshold_j": 10000, "strict_labeled_days": len(route), "strict_dates": [
            route.index[0].strftime("%Y-%m-%d"), route.index[-1].strftime("%Y-%m-%d")],
        "strict_obs_total": int(route.n_cd.sum()), "strict_pred_total": float(route.mu.sum()),
        "unscored_internal_dates": [
            [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")] for start, end in unknown],
        "daily_nll_route3": float(route.nll.mean()), "daily_nll_history9": float(h9.nll.mean()),
        "daily_mae_route3": float(route.abs_error.mean()), "daily_mae_history9": float(h9.abs_error.mean()),
        "rolling_days": WINDOW, "rolling_requires_consecutive_valid_days": True,
        "rolling_valid_end_dates": int(smooth.n_cd.notna().sum()),
        "detail": {"dates": list(DETAIL), "strict_obs_total": int(month.n_cd.sum()),
                   "strict_pred_total": float(month.mu.sum())}, "image": output.name,
    }
    (OUT / "count_plot_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(audit)


if __name__ == "__main__":
    main()
