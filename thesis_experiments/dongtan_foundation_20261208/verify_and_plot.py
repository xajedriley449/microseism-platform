"""Verify independent branches share the 6306 holdout and render the daily-count comparison."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt


HERE = Path(__file__).resolve().parent
TEMPORAL = HERE / "temporal/已核验结果"
TABULAR = HERE / "tabular/控制核验"


def interval(day, delta, block):
    label = day.dt.to_period("M") if block == "month" else (day - day.min()).dt.days // 14
    grouped = delta.groupby(label).agg(["sum", "size"]).to_numpy()
    draw = np.random.default_rng(6306).integers(len(grouped), size=(5000, len(grouped)))
    boot = grouped[draw].sum(axis=1)
    return np.quantile(boot[:, 0] / boot[:, 1], (0.025, 0.975))


def compare_same_input():
    daily = pd.read_csv(TABULAR / "daily_scores.csv", parse_dates=["day"])
    models = ["tabicl_catalogue_operations", "small_tree_catalogue_operations"]
    matched = (daily.loc[daily.model.isin(models) & daily.split.isin(["evaluation", "extension"])]
               .pivot(index=["day", "split", "event_count"], columns="model", values="count_nll").reset_index())
    results = []
    for split, group in matched.groupby("split"):
        delta = group[models[0]] - group[models[1]]
        lo14, hi14 = interval(group.day, delta, "14day")
        lom, him = interval(group.day, delta, "month")
        results.append(dict(split=split, days=len(group), delta_nll=delta.mean(),
                            lo14=lo14, hi14=hi14, lo_month=lom, hi_month=him))
    pd.DataFrame(results).to_csv(TABULAR / "paired_tabicl_vs_small_tree.csv", index=False)
    return daily


def validate_cohort(tab_daily, temporal):
    tab = tab_daily.loc[tab_daily.model.eq("recent_rate")].set_index("split").groupby(level=0).event_count.agg(["size", "sum"])
    base = temporal.loc[temporal.model.eq("recent_rate") & temporal.arm.eq("locked_mix")].set_index("split")
    for split, size, count in (("evaluation", 383, 139), ("extension", 93, 10)):
        assert tab.loc[split].tolist() == [size, count]
        assert base.loc[split, ["days", "events"]].tolist() == [size, count]
        nll = tab_daily.loc[tab_daily.split.eq(split) & tab_daily.model.eq("recent_rate"), "count_nll"].mean()
        np.testing.assert_allclose(nll, base.loc[split, "count_nll"], atol=1e-13, rtol=0)
    key = ["day", "split", "event_count"]
    main = pd.read_csv(TEMPORAL / "daily_count_scores.csv", parse_dates=["day"])
    main = main.loc[main.model.eq("recent_rate") & main.arm.eq("locked_mix")].rename(columns={"events": "event_count"})
    qwen = pd.read_csv(HERE / "text/results/forecast_daily.csv", parse_dates=["day"]).rename(columns={"observed": "event_count"})
    tab_dates = tab_daily.loc[tab_daily.model.eq("recent_rate"), key].reset_index(drop=True)
    for comparison in (main, qwen):
        pd.testing.assert_frame_equal(tab_dates, comparison[key].reset_index(drop=True))
        assert comparison.asof_day.eq((comparison.day - pd.Timedelta(days=2)).dt.strftime("%Y-%m-%d")).all()
    region = pd.read_csv(TABULAR / "regional_scores.csv")
    geo = pd.read_csv(TEMPORAL / "regional_summary.csv")
    for split in ("evaluation", "extension"):
        for budget in (1, 5):
            rows = region.loc[region.split.eq(split) & region.budget.eq(budget) & region.model.eq("recent_rate")]
            record = geo.loc[geo.split.eq(split) & geo.budget.eq(budget) & geo.model.eq("recent_rate")
                             & geo.arm.eq("locked_mix") & geo.calibration.eq("poisson")].iloc[0]
            assert len(rows) == record.days and rows.observed.sum() == record.positive_days
            np.testing.assert_allclose(rows.log_loss.mean(), record.log_loss, atol=1e-13, rtol=0)


def plot(temporal, tabular):
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    colors = ["#687687", "#23648c", "#439187", "#8c7b51", "#685a8f"]
    labels = ["近期率", "Chronos-3 多能级", "Chronos-3 加采动", "同输入小树模型", "TabICLv2 加采动"]
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.7), sharex=True)
    for ax, split, title in zip(axes, ("evaluation", "extension"), ("主留后 383 日", "顺延 93 日"), strict=True):
        count = temporal.loc[temporal.split.eq(split) & temporal.arm.eq("locked_mix")].set_index("model")
        tab = tabular.loc[tabular.split.eq(split)].set_index("model")
        values = [count.at[name, "count_nll"] for name in (
            "recent_rate", "chronos-3_multienergy", "chronos-3_multienergy_operations")]
        values += [tab.at[name, "count_nll"] for name in ("small_tree_catalogue_operations", "tabicl_catalogue_operations")]
        ax.barh(labels, values, color=colors, height=0.58)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_xlabel("日次数负对数似然（越低越好）")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        for i, value in enumerate(values):
            ax.text(value + 0.012, i, f"{value:.4f}", va="center", fontsize=9)
        ax.set_xlim(0, 0.80)
    fig.suptitle("6306 高能矿震日次数同日对照", fontsize=15, y=0.97)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=3)
    fig.savefig(HERE / "6306日次数基础模型对照.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    daily = compare_same_input()
    temporal = pd.read_csv(TEMPORAL / "count_summary.csv")
    tabular = pd.read_csv(TABULAR / "daily_summary.csv")
    validate_cohort(daily, temporal)
    plot(temporal, tabular)
    print(json.dumps({"identical_count_and_region_evaluation_cohorts": True, "matching_baseline_nll": True}))
