"""Verify matched stage comparisons and visualize 6306 and 6307 outputs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_adaptive_transfer import BUFFER_METRES, POLICIES, _paired_14day_interval, _read, _sha, _write


def verify(root):
    for name, digest in _read(root / "verified_outputs.json").items():
        assert _sha(root / name) == digest, name
    event = pd.read_csv(root / "event_scores.csv", dtype={"face":"string"}, parse_dates=["day"])
    key = ["buffer_m", "face", "threshold", "family", "event_id"]
    assert event.groupby(key)["policy"].nunique().eq(len(POLICIES)).all()
    ref = event.query("policy == 'baseline'").set_index(key).sort_index()["nll"]
    for policy in ("fixed", "fading"):
        arm = event.loc[event["policy"].eq(policy)].set_index(key).sort_index()
        assert ref.index.equals(arm.index)
        np.testing.assert_allclose(arm["nll"]-ref, arm["delta"], rtol=0, atol=1e-12)
        fresh = arm.loc[arm["stage"].eq("zero")]
        assert fresh["effective_alpha"].eq(fresh["alpha"]).all()
    dated = event.loc[event["family"].eq("lagged_front") & event["front_asof"].ne("design_cut")]
    assert pd.to_datetime(dated["front_asof"]).le(dated["day"] - pd.Timedelta(days=2)).all()
    first = event.groupby(["buffer_m", "face", "day"])[["prior_cd", "recent_cd"]].nunique()
    assert first.eq(1).all().all()
    scenario_checks = {}
    for radius in BUFFER_METRES:
        path = root / f"6307_scenarios_{radius}m.npz"
        with np.load(path) as data:
            fields = [name for name in data.files if name.split("_")[-1] in POLICIES]
            assert len(fields) == 24
            for key in fields:
                field = data[key]
                assert (field[~data["support"]] == 0).all() and (field[data["support"]] > 0).all()
                np.testing.assert_allclose(field.sum(), 1, rtol=0, atol=1e-12)
        provenance = _read(root / f"6307_provenance_{radius}m.json")
        assert provenance["input_6307_events"] == 0
        cutoff = pd.Timestamp(provenance["snapshot"]).tz_localize(None).normalize()
        assert all(pd.Timestamp(day) < cutoff for day in provenance["dated_source_max"].values())
        if "exclusive_calendar_cutoff" in provenance:
            assert pd.Timestamp(provenance["exclusive_calendar_cutoff"]) == cutoff
            used = provenance["tuning_outcome_dates"]
            assert used and all(pd.Timestamp(row["min"]) <= pd.Timestamp(row["max"]) < cutoff for row in used.values())
        scenario_checks[str(radius)] = len(fields)
    return {"verified_outputs":len(_read(root / "verified_outputs.json")), "paired_event_predictions":len(event),
            "distinct_matched_events":len(ref), "dated_front_rows_checked":len(dated),
            "6307_normalized_maps":scenario_checks}


def plot(root):
    plt.rcParams.update({"font.family":["Microsoft YaHei", "DejaVu Sans"],"axes.unicode_minus":False,
                         "axes.spines.right":False,"axes.spines.top":False})
    summary = pd.read_csv(root / "summary.csv", dtype={"face":"string"})
    data = summary.loc[summary["face"].eq("6306") & summary["stage"].isin(["zero","few","mature"])]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), sharex=True, sharey=True, layout="constrained")
    for threshold, axisrow in zip(("cd","d"), axes, strict=True):
        for family, ax in zip(("static", "lagged_front"), axisrow, strict=True):
            target = data.loc[data["threshold"].eq(threshold) & data["family"].eq(family)]
            for y, stage in enumerate(["zero","few","mature"][::-1]):
                for j, ((radius, policy), row) in enumerate(target.loc[target["stage"].eq(stage)].groupby(["buffer_m", "policy"], sort=True)):
                    assert len(row) == 1
                    x = row.iloc[0]
                    color = "#126c78" if radius == 100 else "#935b27"
                    point = y + 0.12 * (j - 1.5)
                    if np.isfinite(x.lower) and np.isfinite(x.upper):
                        ax.plot([x.lower,x.upper],[point,point],linewidth=1.35,color=color)
                    marker = "o" if policy == "fading" else "D"
                    ax.scatter(x.delta,point,s=18,marker=marker,color=color,facecolors=color if radius == 100 else "none",zorder=3)
            ax.axvline(0, c=".4", ls="--", lw=.9)
            ax.grid(axis="x", color="#e2e6e8")
            ax.set_ylim(-.5,2.5)
            ax.set_yticks([0,1,2], ["至少 10 起", "1–9 起", "0 起"])
            ax.set_title(f'{"C+D" if threshold == "cd" else "D"} 级 · {"静态图纸" if family == "static" else "同一 D−2 前缘"}',loc="left")
    fig.supxlabel("供体相对无供体同条件预测的 NLL 差值")
    fig.suptitle("6306 跨面先验的增量随起报前本面 C+D 历史起数变化\n蓝色 100 m，棕色 250 m；圆点递减权重，菱形固定权重", fontsize=13)
    fig.savefig(root / "6306阶段化迁移.png", dpi=170, facecolor="white")
    plt.close(fig)


def compact_cold(root):
    event = pd.read_csv(root / "event_scores.csv", dtype={"face":"string"}, parse_dates=["day"])
    keys = ["buffer_m", "face", "threshold", "family", "policy"]
    early = event.loc[event["prior_cd"].le(9) & event["policy"].ne("baseline")]
    rows = []
    for label, group in early.groupby(keys):
        group = group.reset_index(drop=True)
        interval = _paired_14day_interval(group, group["day"].min(), group["delta"])
        rows.append(dict(zip(keys, label), events=len(group), days=group["day"].nunique(),
            delta=group["delta"].mean(), lower=interval[0] if interval else np.nan,
            upper=interval[1] if interval else np.nan,
            reference_hits=group["ref_hit20"].sum(), candidate_hits=group["hit20"].sum()))
    pd.DataFrame(rows).to_csv(root / "early_0_to_9.csv", index=False)
    stages = event.loc[event["policy"].eq("fading")].copy()
    keys = ["face", "family", "threshold", "event_id"]
    pairs = stages.loc[stages["buffer_m"].eq(100), keys + ["stage", "delta", "prior_cd"]].merge(
        stages.loc[stages["buffer_m"].eq(250), keys + ["stage", "delta", "prior_cd"]], on=keys,
        suffixes=("_100", "_250"), validate="one_to_one")
    common = pairs.loc[pairs["stage_100"].eq(pairs["stage_250"])]
    common.groupby(["face", "family", "threshold", "stage_100"], as_index=False).agg(
        events=("event_id", "size"), delta100=("delta_100", "mean"), delta250=("delta_250", "mean")).to_csv(
        root / "matched_stage_buffer_sensitivity.csv", index=False)
    pairs.loc[pairs["stage_100"].ne(pairs["stage_250"])].to_csv(root / "stage_changed_cases.csv", index=False)


def plan_plot(root):
    title = {"static":"采前图纸", "100":"推进 100 m", "200":"推进 200 m", "400":"推进 400 m"}
    with np.load(root / "6307_scenarios_100m.npz") as fields:
        x, y = fields["x_edges"], fields["y_edges"]
        polygon = fields["outline"]
        plan = fields["support"]
        shown = {(arm, scope): np.where(plan, fields[f"d_{scope}_{arm}"] * 40000, np.nan)
                 for arm in ("baseline", "fading") for scope in title}
    vmax = max(np.nanmax(mass) for mass in shown.values())
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.4), sharex=True, sharey=True, layout="constrained")
    for j, stage in enumerate(title):
        for i, (arm, text) in enumerate((("baseline", "几何"), ("fading", "先采面校正"))):
            ax = axes[i, j]
            artist = ax.pcolormesh(x, y, shown[(arm, stage)], cmap="cividis", vmin=0, vmax=vmax)
            ax.plot(*polygon.T, color="white", lw=1.0)
            if stage != "static":
                ax.plot([float(stage)]*2, [min(polygon[:,1]),max(polygon[:,1])],color="#fb7d55",linestyle="--",linewidth=1)
            ax.set(aspect="equal", title=f"{title[stage]} · {text}")
    fig.colorbar(artist,ax=axes,label="给定一次 D 级事件的条件概率密度（%/ha）", shrink=.74)
    fig.supxlabel("回采方向局部坐标（m）")
    fig.supylabel("横向局部坐标（m）")
    fig.suptitle("6307 平面情景图 · 公共 100 m 支持域 · 本面目录输入 0 起",fontsize=14)
    fig.savefig(root / "6307共同域情景.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    folder = parser.parse_args().out
    receipt = verify(folder)
    plot(folder)
    compact_cold(folder)
    plan_plot(folder)
    receipt["figure_sha256"] = _sha(folder / "6306阶段化迁移.png")
    receipt["6307_figure_sha256"] = _sha(folder / "6307共同域情景.png")
    receipt["early_summary_sha256"] = _sha(folder / "early_0_to_9.csv")
    _write(folder / "verification.json", receipt)
    print(receipt)
