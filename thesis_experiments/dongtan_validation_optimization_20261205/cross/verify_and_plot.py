"""Independently verify paired event scoring, then visualize the two matched map supports."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_fixed_cohort_transfer import MINING_ORDER, RELEASES, _sha


def verify(path):
    hashes = json.loads((path / "verified_outputs.json").read_text(encoding="utf-8"))
    assert all(_sha(path/name) == digest for name,digest in hashes.items())
    frame = pd.read_csv(path / "event_scores.csv", dtype={"face":"string","donors":"string"},
                        parse_dates=["day","release_day","month_end"])
    keys = ["face","family","timing","threshold","policy","event_id"]
    narrow = frame.loc[frame["buffer_m"].eq(100)].set_index(keys).sort_index()
    wide = frame.loc[frame["buffer_m"].eq(250)].set_index(keys).sort_index()
    assert narrow.index.is_unique and narrow.index.equals(wide.index)
    equal = ["day","energy_j","stage","prior_cd","recent_cd","alpha","half","effective_alpha","front_u_m","month_end","release_day","front_source"]
    pd.testing.assert_frame_equal(narrow[equal], wide[equal])
    for table in (narrow, wide):
        np.testing.assert_allclose(table["nll"]-table["reference_nll"], table["delta"], rtol=0, atol=2e-12)
    old = frame.loc[frame["front_source"].eq("cad_month")]
    assert old["release_day"].le(old["day"]-pd.Timedelta(days=2)).all()
    for name,(delay,excluded) in RELEASES.items():
        ranked = old.loc[old["timing"].eq(name)]
        assert (~ranked["month_end"].dt.month.isin(excluded)).all()
        assert (ranked["release_day"]-ranked["month_end"]).dt.days.eq(delay).all()
    dates = frame.loc[frame["front_source"].eq("daily")]
    assert dates["release_day"].le(dates["day"]-pd.Timedelta(days=2)).all()
    receiver = frame.query("face == '6306' and policy == 'baseline' and family == 'lagged_front'")
    metrics = receiver.groupby(["buffer_m","threshold","event_id"])[["reference_nll","front_u_m"]].nunique()
    assert metrics.eq(1).all().all()
    for face,donors in frame[["face","donors"]].drop_duplicates().itertuples(index=False):
        assert all(MINING_ORDER.index(site) < MINING_ORDER.index(face) for site in donors.split(","))
    return {"hash_verified_files":len(hashes),"same_event_scores_per_support":len(narrow),
            "dated_cad_rows_verified":len(old),"dated_6306_rows_verified":len(dates),
            "6306_forecast_contexts_unchanged_over_cad_assumptions":int(len(metrics))}


def make_figure(path):
    target = pd.read_csv(path/"summary.csv", dtype={"face":"string"}).query("face == '6306' and threshold == 'cd' and policy == 'fading'")
    labels = {"static":"无前缘", "end0":"月末可用", "end14":"延迟 14 日", "end30":"延迟 30 日",
              "quarter_missing":"季末月界缺失", "design_only":"历史只留设计切眼"}
    keys = list(labels)
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"], "axes.unicode_minus":False,
                         "axes.spines.right":False,"axes.spines.top":False})
    fig,axs = plt.subplots(1,2,figsize=(10.8,4.9),sharey=True,layout="constrained")
    for ax,stage,header in zip(axs,("0_to_9","mature"),("本面累计 0–9 起 C+D","本面累计至少 10 起 C+D"),strict=True):
        view = target.loc[target["stage"].eq(stage)]
        for radius,offset,tone in ((100,-.12,"#137083"),(250,.12,"#9c5a27")):
            x = view.loc[view["buffer_m"].eq(radius)].set_index("timing").loc[keys]
            for i, row in enumerate(x.itertuples()):
                y = i + offset
                if np.isfinite([row.lo,row.hi]).all():
                    ax.plot([row.lo,row.hi],[y,y],color=tone,lw=1.5)
                ax.scatter(row.delta,y,color=tone,s=26,label=f"{radius} m" if i == 0 else None,zorder=3)
        ax.axvline(0,color="0.5",ls="--",lw=1)
        ax.grid(axis="x",color="#e3e8eb")
        ax.set_yticks(list(range(len(keys))), [labels[k] for k in keys])
        ax.set_title(header,loc="left",fontweight="bold")
        ax.set_xlabel("相对无供体、同前缘与本面历史的 NLL 差")
    axs[0].invert_yaxis()
    handles, legend_labels = axs[0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc="outside lower center",ncols=2,frameon=False)
    fig.suptitle("6306 跨面增量对地图范围与历史月界可用性的敏感性\n相同网格轴、震例与阶段，两种空间范围共用 100 m 训练折参数",fontsize=13)
    image = path/"6306共同震例与月界敏感性.png"
    fig.savefig(image,dpi=165,facecolor="white")
    plt.close(fig)
    return image


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    audit=verify(args.results)
    chart=make_figure(args.results)
    audit["figure_sha256"]=_sha(chart)
    (args.results/"verification.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,indent=2),flush=True)
