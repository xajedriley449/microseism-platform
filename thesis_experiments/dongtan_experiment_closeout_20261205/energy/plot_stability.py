"""Make a fixed 14-day block coefficient plot for the frozen energy sensitivity."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent


def main():
    frame=pd.read_csv(HERE/"results/threshold_and_weight_summary.csv")
    main=frame.query("contrast == 'optimized_3views_vs_KDE' and split == 'evaluation'")
    picks=[]
    cases=[(10_000,"equal","≥10 kJ，等权"),(30_000,"equal","≥30 kJ，等权"),(50_000,"equal","≥50 kJ，等权"),
           (100_000,"equal","≥100 kJ，等权"),(10_000,"log_weight","≥10 kJ，对数能量加权"),
           (10_000,"capped_energy","≥10 kJ，封顶能量加权")]
    for threshold,weight,title in cases:
        row=main.loc[main["threshold_j"].eq(threshold)&main["weighting"].eq(weight)].iloc[0]
        picks.append((row,title))
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(8.7,4.4),layout="constrained")
    labels=[]
    for y,(r,title) in enumerate(picks):
        lo=max(0,r["delta"]-r["block14_lo"])
        hi=max(0,r["block14_hi"]-r["delta"])
        ax.errorbar(r["delta"],y,xerr=[[lo],[hi]],fmt="o",color="#176b75" if r["threshold_j"]!=100000 else "#926338",
                    capsize=3.5,markersize=5.7,lw=1.6)
        labels.append(f"{title}（{int(r['events'])} 起）")
    ax.axvline(0,color="#303d42",lw=1,ls="--")
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(labels)),labels)
    ax.set_title("6306 主留后期　三视图定位对能量口径的敏感性",loc="left",pad=12,fontsize=13)
    ax.set_xlabel("精简三视图加近期率校正相对 KDE 的密度 NLL 差值（14 日配对区间）")
    ax.grid(axis="x",color="#e5eaed")
    fig.savefig(HERE/"6306能量口径敏感性.png",dpi=175,facecolor="white")


if __name__=="__main__":
    main()
