"""Plot cumulative counts over the shared 6306 evaluation dates."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import dates as mdates, font_manager, pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
SERIES = (
    ("real_history", "真实历史输入", "#16656c", "-"),
    ("random_poisson", "随机历史输入", "#725498", "--"),
    ("recursive_hm", "预测次数递推", "#c75132", "-"),
    ("zero_history", "空历史输入", "#868b92", ":"),
)


def main():
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    data = pd.read_csv(HERE / "counts/daily.csv", parse_dates=["date"])
    reference = data.loc[data.method.eq("real_history")].sort_values("date")
    figure, axis = plt.subplots(figsize=(9.6, 4.7), layout="constrained")
    axis.step(reference.date, reference.observed_cd.cumsum(), where="post", color="#20252c",
              linewidth=2.6, label="实际目录累计")
    for method, label, color, style in SERIES:
        frame = data.loc[data.method.eq(method)].sort_values("date")
        if not reference.date.equals(frame.date.reset_index(drop=True)):
            assert reference.date.tolist() == frame.date.tolist()
        axis.plot(frame.date, frame["mean"].cumsum(), color=color, label=label,
                  linestyle=style, linewidth=2.2)
    axis.set_title("6306 留后回放中不同历史输入的累计次数", loc="left", fontsize=17, pad=12)
    axis.set_ylabel("累计 C+D 次数")
    axis.set_xlabel("2023-04-10 至 2024-01-15 的 254 个合格评价日")
    axis.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axis.set_ylim(bottom=0)
    axis.tick_params(length=0, pad=6)
    axis.grid(axis="y", color="#e1e5ea", linewidth=0.8)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(loc="upper left", frameon=False, ncol=2, fontsize=10)
    figure.savefig(HERE / "counts/cumulative.png", dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
