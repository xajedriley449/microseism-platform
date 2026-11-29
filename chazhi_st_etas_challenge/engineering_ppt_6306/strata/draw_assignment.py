"""Illustrate the actual L08/L09 overlap for one frozen 5 m Z cell."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
font_file = Path("C:/Windows/Fonts/msyh.ttc")
font_manager.fontManager.addfont(str(font_file))
plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(font_file)).get_name(),
                     "axes.unicode_minus":False})
fig, ax = plt.subplots(figsize=(7.8,5.7),dpi=175)
fig.subplots_adjust(left=.135,right=.936,top=.78,bottom=.21)
ax.set_ylim(-585.,-570.)
ax.set_xlim(0,7.15)
ax.add_patch(Rectangle((.43,-576.1),3.32,6.1,facecolor="#d4eceb",ec="none"))
ax.add_patch(Rectangle((.43,-584.75),3.32,8.65,facecolor="#e3eaf2",ec="none"))
ax.fill_between([.43,3.75],-585,-584.75,color="#f5f7f9")
ax.hlines(-576.1,.43,3.75,linestyle="--",lw=1.35,color="#40617e")
ax.text(.58,-571.55,"L08 参考层段",color="#1a696f",fontsize=13)
ax.text(.58,-578.72,"L09 参考层段",color="#334c65",fontsize=13)
ax.text(.57,-575.75,"参考层界 −576.1 m",color="#334c65",fontsize=10)
ax.add_patch(Rectangle((2.48,-579.61),.83,5,facecolor="none",ec="#0f5865",lw=2.4))
ax.plot([2.48,3.31],[-576.1,-576.1],color="#0f5865",lw=2)
ax.text(2.89,-574.43,"一个 Z 格",fontsize=10,color="#124a58",ha="center",va="bottom")
ax.annotate("L08 分到此格概率的 29.8%",xy=(3.25,-575.30),xytext=(4.08,-572.7),
            fontsize=11,color="#1a696f",arrowprops={"color":"#1a696f","arrowstyle":"->","lw":1.5})
ax.annotate("L09 分到此格概率的 70.2%",xy=(3.26,-578.12),xytext=(4.08,-581.0),
            fontsize=11,color="#334c65",arrowprops={"color":"#334c65","arrowstyle":"->","lw":1.5})
for key in ("top","right","bottom"):
    ax.spines[key].set_visible(False)
ax.spines["left"].set_position(("data",.20))
ax.spines["left"].set_color("#71869a")
ax.set_ylabel("参考高程（m）",fontsize=10,color="#43586e")
ax.set_xticks([])
ax.set_yticks([-570,-575,-580,-585])
ax.tick_params(axis="y",colors="#43586e",labelsize=10)
fig.text(.105,.925,"跨层 Z 格按重叠厚度分配",fontsize=21,weight="bold",color="#253950")
fig.text(.105,.855,"以 170 号孔 L08 与 L09 的参考层界为例",fontsize=11.5,color="#43586e")
fig.text(.105,.111,"所用 Z 格为 −579.61 至 −574.61 m，与两层分别重叠 1.49 m 和 3.51 m。",fontsize=10.5,color="#43586e")
fig.text(.105,.065,"图中层界为单孔高程的水平投影。",fontsize=10.5,color="#43586e")
with np.load(HERE.parent/"probability_marginals.npz") as a:
    assert np.any(np.isclose(a["z_edges"],-579.61)) and np.any(np.isclose(a["z_edges"],-574.61))
fig.savefig(HERE/"参考层段叠加示意.png",facecolor="white")
