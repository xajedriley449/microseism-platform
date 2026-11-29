"""Plot the engineering-region replay and paired daily MAE changes."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
font_file = Path("C:/Windows/Fonts/msyh.ttc")
font_manager.fontManager.addfont(str(font_file))
plt.rcParams.update({
    "font.family": font_manager.FontProperties(fname=str(font_file)).get_name(),
    "font.size": 11, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#28333f", "xtick.color": "#344454", "ytick.color": "#344454",
})
codes = ["front", "back", "neighbor_6305", "other"]
labels = ["面前", "面后", "6305 投影", "其余研究域"]
j = json.loads((RESULTS/"main/region_scores.json").read_text(encoding="utf-8"))
summary = pd.DataFrame(j["regions"]).set_index("zone").loc[codes]
fixed = pd.read_csv(RESULTS / "training_share_comparison.csv").query("model == 'training_share'").set_index("zone").loc[codes]

fig, (totals, errors) = plt.subplots(1, 2, figsize=(12.8, 6.0), gridspec_kw={"width_ratios": [1.19, 1]})
fig.subplots_adjust(left=0.085, right=0.963, bottom=0.25, top=0.758, wspace=0.42)
fig.text(0.084, 0.911, "6306 分区期望次数回放", fontsize=24, fontweight="bold", color="#172a3b")
fig.text(0.085, 0.852, "254 个留后日 · 137 条高能目录事件 · 日总次数估计固定", fontsize=12, color="#435365")

x = np.arange(len(labels))
entries = [
    ("目录实测", summary.observed_total, "#2b4054"),
    ("逐震参考场", summary.expected_reference_total, "#91aebf"),
    ("三视图校正", summary.expected_corrected_total, "#137b88"),
    ("按训练期固定比例分配", fixed.expected, "#d39956"),
]
for i, (label, values, color) in enumerate(entries):
    location = x + (i - 1.5) * 0.205
    bars = totals.bar(location, values, width=0.18, color=color, label=label, zorder=4)
    if i == 0:
        totals.bar_label(bars, labels=[str(int(v)) for v in values], padding=3, fontsize=10, color="#23374b")
totals.set_title("各区累计事件次数", loc="left", fontsize=15, pad=10)
totals.set_xticks(x, labels)
totals.set_ylabel("累计次数")
totals.set_ylim(0, 121)
totals.set_axisbelow(True)
totals.grid(axis="y", color="#e2e7eb")
totals.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.15),
              handlelength=1.3, columnspacing=1.35, fontsize=10, borderaxespad=0)

lower = summary.mae_delta_month_lower95.to_numpy()
upper = summary.mae_delta_month_upper95.to_numpy()
delta = summary.mae_delta.to_numpy()
colors = ["#137b88", "#75869a", "#ad6e38", "#ad6e38"]
for i, (estimate, lo, hi, color) in enumerate(zip(delta, lower, upper, colors, strict=True)):
    errors.errorbar(estimate, i, xerr=[[estimate-lo], [hi-estimate]], fmt="o", markersize=7,
                    elinewidth=1.9, capsize=3, color=color, zorder=4)
    errors.text(hi + 0.0011, i, f"{estimate:+.4f}", va="center", fontsize=10, color=color)
errors.axvline(0, color="#738291", linestyle="--", linewidth=1)
errors.set_title("校正前后的逐日绝对误差", loc="left", fontsize=15, pad=10)
errors.set_yticks(np.arange(len(labels)), labels)
errors.set_ylim(3.52, -0.53)
errors.set_xlim(-0.024, 0.019)
errors.set_xlabel("MAE 差（校正后减参考场，次/日）", labelpad=9)
errors.set_xticks([-0.020,-0.010,0,0.010], ["−0.020", "−0.010", "0", "+0.010"])
errors.grid(axis="x", color="#e2e7eb", alpha=0.65)
errors.tick_params(axis="y", length=0)
fig.text(0.085, 0.045, "回采线采用目标日前第 2 日资料。误差图为自然月成块配对 95% 区间，邻采空区和其余区的事件较少。",
         color="#536578", fontsize=10)
fig.savefig(RESULTS / "6306_分区实验.png", dpi=180, facecolor="white")


