"""Plot the registered stations and the matched spatial NLL contrasts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CODE = ROOT.parents[1]
FROZEN = CODE / "dongtan_multilevel_coupling_20261205/coupling/results_convgru"
GNSS = ROOT / "results_convgru"


def main():
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10, "axes.unicode_minus": False})
    fig, (space, scores) = plt.subplots(1, 2, figsize=(12.2, 4.5), layout="constrained",
                                      gridspec_kw={"width_ratios": (1.24, 1.)})
    sites = pd.read_csv(ROOT / "stations_registered.csv")
    events = pd.read_csv(GNSS / "event_scores.csv")
    keep = events.loc[events.split.eq("evaluation") & events.model.eq("reference"), "id"].to_list()
    cases = json.loads((FROZEN / "cohort.json").read_text(encoding="utf-8"))
    xy = np.asarray([event["position_zyx"][:0:-1] for item in cases for event in item["events"] if event["event_id"] in keep])
    assert len(xy) == 125
    axes = np.load(FROZEN / "axes.npz")
    space.scatter(xy[:, 0], xy[:, 1], color="#47627c", alpha=.55, s=12, label="留后 C+D 震源投影")
    space.scatter(sites.local_x, sites.local_y, color="#bf412b", marker="^", s=46, label="图上 GNSS 测站")
    for site in sites.itertuples():
        space.annotate(site.station, (site.local_x, site.local_y), xytext=(6, 5), textcoords="offset points", fontsize=9)
    space.set(xlim=axes["x_edges"][[0, -1]], ylim=axes["y_edges"][[0, -1]],
              xlabel="工作面走向 X（m）", ylabel="横向 Y（m）", title="测站布置与共同留后震源")
    space.set_aspect("equal", adjustable="box")
    space.legend(loc="upper left", frameon=False, fontsize=9)

    offsets = (0.10, -0.10)
    methods = [("geometry", "reference", "站位几何增量"), ("regional", "availability", "区域沉降增量"),
               ("spatial", "regional", "局部空间形变增量")]
    for number, (encoder, label, color) in enumerate((("convgru", "ConvGRU", "#315e83"),
                                                     ("selected", "指数加权", "#bf512e"))):
        pairs = pd.read_csv(ROOT / f"results_{encoder}/paired_month_blocks.csv")
        for row, (candidate, baseline, _) in enumerate(methods):
            selected = pairs.loc[pairs.cohort.eq("evaluation_C+D") & pairs.candidate.eq(candidate) & pairs.baseline.eq(baseline)].iloc[0]
            mean, lo, hi = selected[["delta_nll", "q025", "q975"]].astype(float)
            scores.errorbar(mean, 2 - row + offsets[number], xerr=[[mean - lo], [hi - mean]], capsize=4,
                            fmt="o" if number == 0 else "s", color=color, label=label if row == 0 else None)
    scores.axvline(0, color="#747a81", ls="--", lw=1)
    scores.set(yticks=[2, 1, 0], yticklabels=[entry[2] for entry in methods], ylim=(-.55, 2.55),
               xlabel="逐震三维密度 NLL 差（负值更好）", title="同一批 125 起震例上的增量")
    scores.legend(frameon=False, loc="lower right", fontsize=9)
    scores.grid(axis="x", alpha=.2)
    fig.savefig(ROOT / "GNSS站位与空间增量.png", dpi=230, bbox_inches="tight")

    slopes = pd.read_csv(GNSS / "lagged_station_slopes.csv", index_col=0, parse_dates=True)
    calibration = json.loads((GNSS / "protocol.json").read_text(encoding="utf-8"))
    normalized = (slopes - pd.Series(calibration["station_medians"])) / pd.Series(calibration["station_scales"])
    bounds = (("validation", "2022-07-24", "2022-12-31"), ("evaluation", "2023-01-01", "2023-10-23"))
    rows = []
    for stage, start, stop in bounds:
        period = normalized.loc[start:stop]
        for station in period:
            values = period[station].dropna()
            rows.append({"split": stage, "station": station, "days": len(values),
                         "median_standardized_unclipped_slope": values.median(),
                         "fraction_abs_standardized_slope_exceeds_4": values.abs().gt(4).mean()})
    pd.DataFrame(rows).to_csv(ROOT / "lagged_slope_distribution.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
