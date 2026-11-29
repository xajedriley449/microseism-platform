"""Summarize the advance-anchored runs and check the chronological donor dates."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from report_plots import plot_setup


FACES=("6306","1208","7303","7304")
STUDY=HERE/"advance_anchored"


def summarize():
    whole=STUDY/"whole_face"
    all_pairs=[]
    checks=[]
    for face in FACES:
        folder=whole/face
        fit=json.loads((folder/"fit.json").read_text(encoding="utf-8"))
        source_check=set(fit["sources"])==set(FACES)-{face}
        assert source_check
        data=pd.read_csv(folder/"paired.csv",dtype={"site":str})
        data.insert(1,"triview_weight",fit["triview_weight"])
        all_pairs.append(data)
        latest=[]
        for donor in fit["sources"]:
            donor_scores=pd.read_csv(HERE/"fits"/donor/"day_scores.csv")
            latest.append(donor_scores.date.max())
        current=pd.read_csv(folder/"day_scores.csv")
        target_since=np.datetime64(current.date.min())-np.timedelta64(14,"D")
        checks.append({"target":face,"first_target_issue":current.date.min(),"latest_donor_issue":max(latest),
                       "passes_14d_forward_guard":bool(np.datetime64(max(latest))<target_since)})
    result=pd.concat(all_pairs,ignore_index=True)
    result.to_csv(STUDY/"all_paired.csv",index=False)
    pd.DataFrame(checks).to_csv(STUDY/"chronology.csv",index=False)
    return result.query("metric=='xyz_nll'")


def draw(pairs):
    plt=plot_setup()
    fig,ax=plt.subplots(figsize=(10.2,4.35),layout="constrained")
    ax.axvline(0,color="#5a6870",lw=1,ls="--")
    y=np.arange(len(FACES))[::-1]
    for label,leader,color,d,marker in (
        ("相对上轮最强XZ","original_xz","#126b63",.12,"o"),
        ("相对新推进平移XZ","transported_xz","#94512b",-.12,"s"),
    ):
        group=pairs[pairs.reference.eq(leader)].set_index("site").reindex(FACES)
        err=[group.delta-group.q025,group.q975-group.delta]
        ax.errorbar(group.delta,y+d,xerr=err,fmt=marker,c=color,lw=1.8,capsize=3,label=label)
    ax.set_yticks(y,labels=FACES)
    ax.set_xlabel("联合XYZ位置 NLL 差（负值为改善）")
    ax.set_title("推进平移后加入小权重三视图校正",fontsize=15,fontweight="bold")
    ax.set_ylim(-.45,3.55)
    ax.grid(axis="x",alpha=.18)
    ax.legend(loc="lower left",frameon=False,fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(STUDY/"推进平移后的XYZ评分.png",dpi=175,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    draw(summarize())
