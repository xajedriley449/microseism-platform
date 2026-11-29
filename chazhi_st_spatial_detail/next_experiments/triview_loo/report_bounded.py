"""Summarize the same-fold bounded model against each best single-view score."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from report_plots import plot_setup


VIEWS = ("xyz_nll","xy_nll","xz_nll","yz_nll")
SINGLES = ("xy_only","xz_only","yz_only")
SITES = ("6306","1208","7303","7304")


def collect(folder):
    summary=pd.read_csv(folder/"summary.csv",dtype={"site":str}).set_index(["site","model"])
    paired=pd.read_csv(folder/"paired_14d.csv",dtype={"site":str})
    paired=paired[(paired.unit=="event")&(paired.comparison=="tri_bounded")].set_index(["site","reference","metric"])
    rows=[]
    for site in SITES:
        if site not in summary.index.get_level_values(0):
            continue
        for view in VIEWS:
            baseline=summary.loc[site].loc[list(SINGLES),view].idxmin()
            line=paired.loc[(site,baseline,view)]
            candidate=summary.loc[(site,"tri_bounded"),view]
            zero=summary.loc[(site,baseline),view]
            np.testing.assert_allclose(line.delta,candidate-zero,atol=1e-10)
            rows.append({"site":site,"projection":view,"best_single_view":baseline,
                         "baseline_nll":zero,"bounded_nll":candidate,
                         "delta":line.delta,"q025":line.q025,"q975":line.q975})
    return pd.DataFrame(rows)


def plot(whole,forward):
    plt=plot_setup()
    fig,axes=plt.subplots(1,2,figsize=(11.7,5.15),layout="constrained",gridspec_kw={"width_ratios":[1,1]})
    fig.suptitle("限制平面改动的三视图融合与最强单视图对照",fontsize=15,fontweight="bold")
    palette=plt.get_cmap("RdBu_r")
    for ax,d,title in zip(axes,[whole,forward],["四面轮流留出","仅用更早的供体档案"]):
        p=d.pivot(index="site",columns="projection",values="delta").loc[:,list(VIEWS)]
        p=p.reindex([s for s in SITES if s in p.index])
        chart=ax.imshow(np.clip(p,-.03,.03),cmap=palette,vmin=-.03,vmax=.03,aspect="auto")
        for i,site in enumerate(p.index):
            for j,view in enumerate(VIEWS):
                cell=d[(d.site==site)&(d.projection==view)].iloc[0]
                col="white" if abs(cell.delta)>.023 else "#172e39"
                x=cell.best_single_view.replace("_only","").upper()
                ax.text(j,i-.07,f"{cell.delta:+.3f}",color=col,ha="center",va="center",fontsize=11,fontweight="bold")
                ax.text(j,i+.19,f"对照 {x}",color=col,ha="center",va="center",fontsize=8)
        ax.set_xticks(range(4),["XYZ","XY","XZ","YZ"])
        ax.set_yticks(range(len(p)),p.index)
        ax.set_title(title,fontsize=11)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    c=fig.colorbar(chart,ax=axes.tolist(),location="bottom",shrink=.57,pad=.025,aspect=35,extend="both")
    c.set_label("每震位置 NLL 差  ·  蓝色改善  ·  红色退步")
    fig.supxlabel("同面同项采用三个单视图中最低的留出评分作为对照。色标截断不改变显示数值。",fontsize=9)
    fig.savefig(ROOT/"assessment"/"有界三视图与最强单视图.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    entire=collect(ROOT/"assessment")
    chronological=collect(ROOT/"assessment_archive_forward")
    entire.to_csv(ROOT/"assessment"/"bounded_vs_best_single.csv",index=False)
    chronological.to_csv(ROOT/"assessment_archive_forward"/"bounded_vs_best_single.csv",index=False)
    plot(entire,chronological)
