"""Check the contribution of the low-energy history under different time blocks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
METHODS = {"no_mining_plus_multienergy": "多能级校正", "no_mining_plus_gentle_mixture": "平滑混合"}


def interval(errors, blocks):
    cluster = pd.DataFrame({"err":errors, "block":blocks}).groupby("block")["err"].agg(["sum", "size"])
    n = len(cluster)
    boot = np.random.default_rng(632026).integers(n, size=(12_000, n))
    sums, sizes = cluster["sum"].to_numpy(), cluster["size"].to_numpy()
    history = sums[boot].sum(axis=1) / sizes[boot].sum(axis=1)
    minimum, maximum = np.quantile(history, [0.025, 0.975])
    return {"blocks": n, "ci_low": minimum, "ci_high": maximum}


def main():
    data = pd.read_csv(OUT / "event_scores.csv", parse_dates=["day"])
    paired = data.pivot(index=["day", "event_id", "history_cd"], columns="model", values="xyz_nll").reset_index()
    assert len(paired) == 60 and paired["day"].nunique() == 44
    phases = {"全部 60 起": np.ones(len(paired), dtype=bool), "2025 年 57 起": paired["day"].dt.year.eq(2025),
             "稀疏震情 14 起": paired["history_cd"].le(4), "较充足震情 46 起": paired["history_cd"].ge(5)}
    table = []
    for phase, mask in phases.items():
        frame = paired.loc[mask].reset_index(drop=True)
        month = frame["day"].dt.to_period("M")
        fortnight = (frame["day"] - pd.Timestamp("2024-04-21")).dt.days // 14
        for model in METHODS:
            error = frame[model] - frame["no_mining_plus_CD"]
            loo = [error.loc[month.ne(m)].mean() for m in month.unique()]
            for name, labels in (("month", month), ("14_days", fortnight)):
                table.append({"phase":phase, "model":model, "blocking":name, "events":len(frame),
                              "delta":error.mean(), "leave_one_month_out_min":min(loo),
                              "leave_one_month_out_max":max(loo), **interval(error, labels)})
    table = pd.DataFrame(table)
    table.to_csv(OUT / "history_branch_robustness.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    month_table = table.loc[table["blocking"].eq("month")]
    positions = np.arange(len(phases))
    for idx, (method, label) in enumerate(METHODS.items()):
        branch = month_table.loc[month_table["model"].eq(method)]
        values = branch["delta"].to_numpy()
        error = np.stack((values - branch["ci_low"].to_numpy(), branch["ci_high"].to_numpy() - values))
        ax.errorbar(values, positions + (-0.13 if idx == 0 else 0.13), xerr=error, fmt=("o" if idx == 0 else "D"),
                    capsize=4, linewidth=1.3, color=("#1E6271" if idx == 0 else "#B35635"), label=label)
    ax.axvline(0, color="#67717B", linestyle="--", linewidth=1)
    ax.set(yticks=positions, yticklabels=list(phases), xlabel="相对仅用 C+D 历史校正的三维密度 NLL 差")
    ax.set_title("6306 后续目录的历史能级分支对照", loc="left", fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(OUT / "6306后续目录稀疏震情对照.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False,
                         "axes.spines.top":False, "axes.spines.right":False})
    main()
