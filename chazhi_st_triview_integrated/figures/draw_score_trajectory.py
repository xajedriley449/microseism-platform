"""Plot actual paired-location-score changes across the two historical replays."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1] / "chazhi_st_etas_challenge"
KEYS = ["date", "event_id"]


def series(source, mode, site, expected):
    rows = pd.read_csv(source, dtype={"site": str})
    rows = rows[(rows.site == site) & (rows.cohort == "common") & (rows.method == mode)]
    result = rows.set_index(KEYS).mass_nll.sort_index()
    if len(result) != expected or not result.index.is_unique:
        raise ValueError(f"Invalid event support: {site}/{mode}")
    return result


def render(ax, site, source, model, count, title):
    original = series(EXPERIMENT / "results/event_forecasts.csv", "route3", site, count)
    updated = series(source, model, site, count)
    if not original.index.equals(updated.index):
        raise ValueError(f"Forecast and reference event identities disagree at {site}")
    delta = pd.DataFrame({"difference": updated-original}).reset_index()
    converted = pd.to_datetime(delta.date)
    delta["issue"] = converted
    delta["month"] = converted.dt.to_period("M")
    for i, (month, chunk) in enumerate(delta.groupby("month")):
        if i % 2 == 0:
            ax.axvspan(month.start_time, month.end_time, color="#e8f1f2", alpha=.55, zorder=0)
        ax.hlines(chunk.difference.mean(), chunk.issue.min(), chunk.issue.max(),
                  color="#215a69", linewidth=2.5, label="月内平均差值" if i == 0 else None, zorder=4)
    ax.scatter(converted, delta.difference, s=15, facecolor="#419691", alpha=.68, edgecolor="none",
               label="同事件 NLL 差值", zorder=3)
    ax.axhline(0, color="#56636a", linewidth=.8, linestyle="--", zorder=2)
    ax.set_title(f"{title}  {count} 震，平均差 {delta.difference.mean():+.3f}", loc="left", pad=8, weight="bold")
    ax.set_ylabel("差值（每震）")
    ax.set_xlim(converted.min() - pd.Timedelta(days=4), converted.max() + pd.Timedelta(days=4))
    ax.xaxis.set_major_locator(dates.MonthLocator())
    ax.xaxis.set_major_formatter(dates.DateFormatter("%Y.%m"))
    ax.tick_params(axis="both", length=3, color="#647782")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25, linewidth=.55)
    ax.legend(loc="lower left", fontsize=8.5, frameon=False, ncol=2, borderaxespad=0.6)


def main():
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 10})
    fig, panels = plt.subplots(2, 1, figsize=(8.8, 6.0), layout="constrained")
    render(panels[0], "6306", EXPERIMENT / "trained_optimization/6306/extended/evaluation_events.csv",
           "trained_triview_residual", 137, "东滩 6306  学习三视图校正")
    render(panels[1], "1208", EXPERIMENT / "1208_optimization/protected/evaluation_events.csv",
           "protected_calibration", 105, "石拉乌素 1208  保留关注区的校正")
    panels[1].set_xlabel("留后事件日期")
    fig.savefig(HERE / "paired_score_trajectory.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
