"""Plot the two preregistered marginal controls on a shared NLL scale."""
from pathlib import Path
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

D=Path(__file__).resolve().parent
c=pd.concat([pd.read_csv(D/f"{x}_paired.csv") for x in ("historical","later")]).query("group=='C+D'")
contrasts=[
    ("sections","baseline","固定XY", "#83939b"),
    ("sections","baseline_z_matched","固定XY与全域高程", "#006f70"),
    ("sections_z_matched","baseline","反向匹配全域高程", "#255a8f"),
]
periods=[("evaluation","主评价 139起"),("extension","顺延 10起"),("later","后续 60起")]
font=FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
plt.rcParams["axes.unicode_minus"]=False
fig,ax=plt.subplots(figsize=(10.5,5.2))
ax.axvline(0,color="#637883",ls="--",lw=1.05)
for index,(split,period) in enumerate(periods):
    for j,(candidate,ref,label,color) in enumerate(contrasts):
        key=(c.split.eq(split)&c.candidate.eq(candidate)&c.reference.eq(ref))
        row=c.loc[key].iloc[0]
        y=(2-index)*2 - .38*(j-1)
        point=row.delta_cond_z_nll
        ax.hlines(y+.105,row.month_lower,row.month_upper,color=color,lw=.9,alpha=.55)
        ax.errorbar(point,y,xerr=[[point-row.block14_lower],[row.block14_upper-point]],
                    color=color,marker="o",lw=1.65,capsize=3.3,label=label if index==0 else None)
        ax.text(.063,y,f"{point:+.3f}",va="center",fontsize=10,color=color)
ax.set_xlim(-.58,.14)
ax.set_ylim(-.75,4.75)
ax.set_yticks([4,2,0],[x[1] for x in periods],fontproperties=font,fontsize=11)
ax.set_xlabel("条件高程负对数似然差（校正场减对照场）",fontproperties=font,fontsize=11)
ax.set_title("三组评价中双剖面校正的条件高程得分",fontproperties=font,fontsize=15,pad=14)
ax.grid(axis="x",lw=.6,alpha=.25)
ax.tick_params(axis="y",length=0)
for side in ("right","top","left"):
    ax.spines[side].set_visible(False)
ax.legend(loc="upper left",bbox_to_anchor=(0,-.23),ncol=3,prop=font,frameon=False)
fig.text(.16,.04,"粗线为14日块、细线为自然月块配对95%区间。后续队列采用无采动底场，仅评价条件落点。",fontproperties=font,fontsize=9,color="#455764")
fig.subplots_adjust(left=.16,right=.97,top=.86,bottom=.27)
fig.savefig(D/"6306剖面关联对照.png",dpi=220,facecolor="white")

