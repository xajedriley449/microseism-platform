"""Draw the accumulation and donor-omission sensitivity for the matched early window."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"


def main():
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False})
    results=pd.read_csv(OUT/"summary.csv").query("family == 'lagged_front'")
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    stages=["le2","le5","le9","le19","le39","ge10"]
    titles=["≤2","≤5","≤9","≤19","≤39","≥10"]
    a,b=axes
    styles={"cd":("C+D", "#256977"),"d":("D", "#bc6841")}
    a.set_title("按本面累计震例划分的结果",loc="left",pad=10)
    b.set_title("较早阶段的供体移除影响",loc="left",pad=10)
    all_groups=["all_frozen","drop_6304_frozen","drop_6305_frozen","drop_6303_frozen"]
    for t,(label,color) in styles.items():
        selection=results.query("group == 'all_frozen' and threshold == @t").set_index("window").loc[stages]
        x=np.arange(len(stages),dtype=float)
        x+=0.055 if t=="cd" else -0.055
        a.scatter(x,selection.delta_event_mean,label=label,color=color,s=20,zorder=5)
        a.plot(x[:5],selection.delta_event_mean.iloc[:5],color=color,lw=1)
        available=selection.lo.notna().to_numpy()
        p=selection.iloc[np.where(available)[0]]
        a.errorbar(x[available],p.delta_event_mean,yerr=[p.delta_event_mean-p.lo,p.hi-p.delta_event_mean],
                   fmt="none",color=color,capsize=3,alpha=0.65)
        chosen=results.query("window == 'le9' and threshold == @t").set_index("group").loc[all_groups]
        slot=np.arange(len(all_groups),dtype=float)+(0.11 if t=="cd" else -0.11)
        b.scatter(slot,chosen.delta_event_mean,color=color,s=20,zorder=5)
        recalib=results.query("window == 'le9' and threshold == @t").set_index("group")
        values=recalib.loc[[g.replace("_frozen","_retuned") for g in all_groups[1:]],"delta_event_mean"]
        b.scatter(slot[1:],values,facecolors="none",edgecolors=color,s=33,zorder=5)
        for sx,sy,sy2 in zip(slot[1:],chosen.delta_event_mean.iloc[1:],values):
            b.plot([sx,sx],[sy,sy2],color=color,lw=1)
    a.set_xticks(range(len(stages)),titles)
    a.set_xlabel("目标日前 D−2 已知的本面 C+D 累计起数")
    b.set_xticks(range(len(all_groups)),["全供体","移除 6304","移除 6305","移除 6303"])
    b.set_xlabel("实心为冻结权重，空心为去除该面后重选权重")
    for axis in axes:
        axis.axhline(0,color="#424a52",linestyle="--",lw=1)
        axis.grid(axis="y",color="#eeeeee")
        axis.set_ylabel("迁移相对共同前缘基线的 NLL 差")
    a.legend(loc="lower right",frameon=False)
    fig.suptitle("6306 跨工作面迁移的收尾复核",fontsize=15)
    fig.savefig(OUT/"6306供体与早期窗口收尾复核.png",dpi=170,facecolor="white")


if __name__=="__main__":
    main()
