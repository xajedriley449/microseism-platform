"""Plot the frozen 1208 occurrence replay and its zero-advance challenge."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import dates as mdates, font_manager, pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RATE = HERE / "rate"
START = pd.Timestamp("2023-08-01")
STOP = pd.Timestamp("2023-09-26")
SERIES = {
    "frozen_engineering": ("原跨面次数模型", "#6a6975", "--"),
    "additive_6306": ("6306 状态次数模型", "#b16a35", "-"),
    "source_active_local_idle_1208": ("源面推进率＋1208 早期停推进率", "#00736c", "-"),
    "additive_1208_local": ("1208 早期本面拟合", "#637eb5", ":"),
}


def main():
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    daily = pd.read_csv(RATE / "daily_rates.csv", dtype={"site": str}, parse_dates=["date"])
    daily = daily.loc[daily.site.eq("1208") & daily.date.between("2023-07-15", STOP)]
    summary = pd.read_csv(RATE / "summary.csv", dtype={"site": str})
    challenge = summary.loc[summary.scope.eq("zero_reconciled_57")].set_index("model")
    assert challenge.days.eq(57).all() and challenge.observed_cd.eq(0).all()

    figure, (left, right) = plt.subplots(1, 2, gridspec_kw={"width_ratios": (2.2, 1.0)},
                                         figsize=(12.2, 4.5), layout="constrained")
    figure.suptitle("1208　|　连续零推进期间的 C+D 发生概率", x=0.05, ha="left", fontsize=17)
    left.axvspan(START, STOP, color="#e6f1ed", zorder=-2)
    left.text(START + pd.Timedelta(days=3), 97, "57 日 SOS 对账期，实测 0 条 C+D", fontsize=9,
              color="#185747", va="top")
    for model, (label, color, style) in SERIES.items():
        probability = -100 * np.expm1(-daily[model])
        left.plot(daily.date, probability, color=color, linewidth=2, linestyle=style, label=label)
    positive = daily.loc[daily.eligible & daily.n_cd.gt(0)]
    left.scatter(positive.date, np.full(len(positive), 88), marker="|", color="#25242b", s=65, label="同日实测有 C+D")
    left.set_ylabel("当日至少一次 C+D 的概率（%）", fontsize=10)
    left.set_ylim(0, 100)
    left.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    left.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    left.legend(loc="lower left", bbox_to_anchor=(0, -0.35), ncol=2, frameon=False, fontsize=8.5)
    left.grid(axis="y", color="#e2e4ea", lw=0.7)
    left.set_axisbelow(True)

    rows = list(SERIES)
    values = challenge.loc[rows, "predicted_expected_cd"]
    positions = np.arange(len(rows))
    right.barh(positions, values, height=0.55, color=[SERIES[key][1] for key in rows])
    right.set_yticks(positions, ["原跨面", "6306 状态", "源面＋本面停推", "1208 本面"], fontsize=9)
    right.invert_yaxis()
    right.set_xlabel("57 日累计期望 C+D 次数", fontsize=10)
    right.set_xlim(0, 43)
    for loc, value in enumerate(values):
        right.text(value + 0.55, loc, f"{value:.2f}", va="center", fontsize=9)
    for axis in (left, right):
        axis.tick_params(length=0, pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.savefig(RATE / "1208_stoppage_replay.png", dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
