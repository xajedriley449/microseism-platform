"""Date-locked probability maps, calibration, historical availability and spatial residuals."""

from pathlib import Path

import numpy as np
import pandas as pd

from pooled_spatial_data import CNN, FUSED, OUTPUT, POOL, STAT, TWO
from report_plots import plot_setup


HERE = OUTPUT/"assessment"
FACES = ("6306","1208","7303","7304")
NAMES = {STAT:"统计 · 纯工况",CNN:"CNN · 纯工况",POOL:"统计 · 7天汇总",TWO:"统计 · 两窗汇总",FUSED:"CNN · 7天汇总",
         "stat_static_layout":"统计 · 静态布局","stat_plan_nominal":"统计 · 名义计划",
         "stat_plan_mix":"统计 · 混合计划","cnn_plan_mix":"CNN · 混合计划"}
COLORS = {STAT:"#48728c",POOL:"#007e67",FUSED:"#be5534",CNN:"#917ab7",
          "stat_plan_mix":"#007e67","cnn_plan_mix":"#be5534"}


def density(packet, field):
    area = np.multiply.outer(np.diff(packet["x_edges"]),np.diff(packet["y_edges"]))
    return field / field.sum() / area * 1_000_000  # percent per hectare


def draw(ax, packet, field, norm, *, cumulative=False, show_front=True, absolute=False):
    from matplotlib.collections import LineCollection
    x,y = packet["x_edges"],packet["y_edges"]
    z = 100*field if absolute else density(packet,field)
    pic = ax.pcolormesh(x,y,z.T,cmap="YlOrRd",norm=norm,shading="flat",rasterized=True)
    if "outline_segments" in packet:
        seg = np.asarray(packet["outline_segments"]).reshape(-1,2,2)
        ax.add_collection(LineCollection(seg,colors="#4a5053",linewidths=.75))
    fronts = np.asarray(packet["front_segments"]).reshape(-1,2,2)
    fronts = fronts[np.isfinite(fronts).all(axis=(1,2))]
    if len(fronts) and show_front:
        ends = fronts[[0,-1]] if cumulative and len(fronts)>1 else fronts[:1]
        ax.add_collection(LineCollection(ends,colors="#56595e",linestyles="--",linewidths=.8))
    pts = packet["observed_xy"]
    if len(pts):
        size = 20 if len(pts)<45 else 12
        ax.scatter(pts[:,0],pts[:,1],s=size,facecolors="none",edgecolors="#f7f9f8",linewidths=1.8,zorder=4)
        ax.scatter(pts[:,0],pts[:,1],s=size,facecolors="none",edgecolors="#143f65",linewidths=.8,zorder=5)
    ax.set_aspect("equal")
    ax.set_xlim(x[0],x[-1])
    ax.set_ylim(y[0],y[-1])
    ax.tick_params(labelsize=8)
    ax.spines[["top","right"]].set_visible(False)
    return pic


def map_norm(pairs):
    from matplotlib.colors import PowerNorm
    values = np.concatenate([density(p,v).ravel() for p,v in pairs])
    return PowerNorm(gamma=.62,vmin=0,vmax=max(.001,float(np.quantile(values,.998))))


def gallery(plt, name):
    sources = [OUTPUT/mode/"whole_face"/name/"calendar_28d.npz" for mode in ("cold","rolling")]
    packets = [dict(np.load(k,allow_pickle=False)) for k in sources]
    groups = [("stat_static_layout","stat_plan_mix","cnn_plan_mix"),(STAT,POOL,FUSED)]
    norm = map_norm([(p,p[k]) for p,ks in zip(packets,groups) for k in ks])
    fig,axes = plt.subplots(2,3,figsize=(13,7.15),layout="constrained")
    fig.get_layout_engine().set(hspace=.12, h_pad=.09)
    first,last = packets[0]["dates"][[0,-1]]
    fig.suptitle(f"{name} 工作面  |  同一时段的预测与实测点\n{first} 至 {last}，{len(packets[0]['dates'])} 个可评分日，{len(packets[0]['observed_xy'])} 起目标事件",
                 fontsize=15,fontweight="bold")
    for row,(packet,keys) in enumerate(zip(packets,groups)):
        np.testing.assert_array_equal(packet["dates"],packets[0]["dates"])
        np.testing.assert_allclose(packet["observed_xy"],packets[0]["observed_xy"])
        for j,key in enumerate(keys):
            ax = axes[row,j]
            image = draw(ax,packet,packet[key],norm,cumulative=True,show_front=key!="stat_static_layout")
            ax.set_title(f"{NAMES[key]}  ·  预计 {packet[key].sum():.1f} 起",fontsize=11)
            if j==0:
                ax.set_ylabel(("采前计划" if row==0 else "开采后滚动")+"\n横向位置 (m)")
            if row==1:
                ax.set_xlabel("沿工作面推进方向的位置 (m)",fontsize=9)
    cb = fig.colorbar(image,ax=axes.ravel().tolist(),location="bottom",shrink=.6,aspect=50,pad=.015,extend="max")
    cb.set_label("区间预计事件的条件位置密度（%/公顷）   ○ 实测目标事件   虚线为时段起止推进线，上排采用名义计划",fontsize=10)
    fig.savefig(HERE/f"maps_28d_{name}.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


def daily(plt, name, mode):
    paths = sorted((OUTPUT/mode/"whole_face"/name/"cases").glob("*.npz"))
    keys = ([STAT,POOL,CNN,FUSED] if mode=="rolling" else ["stat_static_layout","stat_plan_nominal","stat_plan_mix","cnn_plan_mix"])
    packets = []
    for path in paths:
        with np.load(path,allow_pickle=False) as a:
            needed = ["x_edges","y_edges","observed_xy","front_segments","outline_segments"]
            needed += [f"{k}_{suffix}" for k in keys for suffix in ("p","mu")]
            packets.append({key:a[key] for key in needed if key in a})
    norm = map_norm([(p,p[k+"_p"]) for p in packets for k in keys])
    fig,axes = plt.subplots(len(packets),len(keys),figsize=(15.4,7.7),squeeze=False,layout="constrained")
    title = "滚动预测" if mode=="rolling" else "采前计划预测"
    fig.suptitle(f"{name} 工作面  |  {title}在三个预先按日历选定的日期上的表现",fontsize=15,fontweight="bold")
    for row,(path,packet) in enumerate(zip(paths,packets)):
        for j,key in enumerate(keys):
            ax = axes[row,j]
            image = draw(ax,packet,packet[key+"_p"],norm,show_front=key!="stat_static_layout")
            mu = float(packet[key+"_mu"])
            ax.set_title((NAMES[key]+"\n" if row==0 else "")+f"预计 {mu:.2f} 起",fontsize=10)
            if j==0:
                ax.set_ylabel(f"{path.stem}\n实测 {len(packet['observed_xy'])} 起",fontsize=9)
            if row==len(packets)-1:
                ax.set_xlabel("推进方向 (m)",fontsize=9)
    cb = fig.colorbar(image,ax=axes.ravel().tolist(),location="bottom",shrink=.6,aspect=55,pad=.02,extend="max")
    cb.set_label("日条件位置密度（%/公顷）   ○ 当日实测目标事件   虚线为推进线",fontsize=10)
    fig.savefig(HERE/f"daily_{mode}_{name}.png",dpi=145,bbox_inches="tight")
    plt.close(fig)


def residual_plot(plt, name):
    from matplotlib.colors import TwoSlopeNorm
    fig,axes = plt.subplots(2,3,figsize=(13.5,6.3),layout="constrained")
    fig.suptitle(f"{name} 工作面  |  目标事件的空间残差",fontsize=15,fontweight="bold")
    keys = ("stat_plan_mix",POOL,FUSED)
    for row,scale in enumerate((50,150)):
        layers = []
        for key in keys:
            mode = "cold" if key=="stat_plan_mix" else "rolling"
            path = OUTPUT/mode/"whole_face"/name/"multiscale_residuals.npz"
            with np.load(path,allow_pickle=False) as v:
                obs,_,expected = v[f"{key}_{scale}"]
                layers.append((obs-expected,v[f"x_{scale}"],v[f"y_{scale}"]))
        limit = max(1.,max(np.abs(v[0]).max() for v in layers))
        for j,(key,(r,x,y)) in enumerate(zip(keys,layers)):
            ax = axes[row,j]
            image = ax.pcolormesh(x,y,r.T,shading="flat",cmap="RdBu_r",norm=TwoSlopeNorm(vcenter=0,vmin=-limit,vmax=limit))
            ax.set_aspect("equal")
            ax.set_title(("采前 · " if j==0 else "滚动 · ")+NAMES[key],fontsize=11)
            if j==0:
                ax.set_ylabel(f"{scale} m 分区\n横向位置 (m)")
            if row==1:
                ax.set_xlabel("推进方向 (m)")
        fig.colorbar(image,ax=axes[row].tolist(),location="right",shrink=.75,label="实测 − 预计（起）")
    fig.supxlabel("按当日实测总数加权预测位置场，红色为低估，蓝色为高估",fontsize=10)
    fig.savefig(HERE/f"residual_{name}.png",dpi=145,bbox_inches="tight")
    plt.close(fig)


def reliability_plot(plt):
    fig,axes = plt.subplots(2,4,figsize=(14,6.9),layout="constrained",sharex=True,sharey=True)
    fig.suptitle("当天至少发生一次目标事件的概率校准",fontsize=15,fontweight="bold")
    for row,mode in enumerate(("cold","rolling")):
        for j,face in enumerate(FACES):
            d = pd.read_csv(OUTPUT/mode/"whole_face"/face/"reliability.csv")
            keys = ("stat_plan_mix","cnn_plan_mix") if row==0 else (STAT,POOL,CNN,FUSED)
            ax = axes[row,j]
            ax.plot([0,1],[0,1],ls="--",lw=.8,color="#788590")
            for key in keys:
                t = d[d.model.eq(key)]
                ax.scatter(t.mean_forecast,t.observed_any,s=12+3*np.sqrt(t.days),c=COLORS[key],alpha=.8,label=NAMES[key])
            ax.set_aspect("equal")
            ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03))
            ax.set_title(face)
            if j==0:
                ax.set_ylabel(("采前计划" if row==0 else "滚动预测")+"\n实测有震日比例")
            if row==1:
                ax.set_xlabel("预测有震概率")
            if j==3:
                ax.legend(loc="lower right",fontsize=7,framealpha=.8)
    fig.supxlabel("每点为10个百分点的概率区间，点的大小随区间内日期数增加",fontsize=10)
    fig.savefig(HERE/"occurrence_calibration.png",dpi=155,bbox_inches="tight")
    plt.close(fig)


def availability_plot(plt):
    fig,axes = plt.subplots(1,4,figsize=(13.5,3.8),layout="constrained")
    fig.suptitle("同一批完整档案日期上，接入最近几天的真实记录会怎样改变预测",fontsize=14,fontweight="bold")
    keys = ["cnn_none","cnn_last1","cnn_last3",FUSED]
    for ax,face in zip(axes,FACES):
        t = pd.read_csv(OUTPUT/"rolling"/"whole_face"/face/"summary.csv").query("cohort=='full'").set_index("model")
        l = t.loc[keys]
        ax.plot([0,1,3,7],l.mass_nll,"-o",color="#007e67",lw=2)
        ax.set(xticks=[0,1,3,7],xlabel="可用的最近天数",title=f"{face}  ·  {int(l.events.iloc[0])} 起")
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("空间 NLL（低为优）")
    fig.savefig(HERE/"availability_curve.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


def pause_plot(plt, name):
    from matplotlib.colors import PowerNorm
    import torch
    from forecast_pooled_cold import PureForecast
    from pooled_spatial_data import COLD, read_json
    root = OUTPUT/"cold"/"whole_face"/name
    schedule = pd.read_csv(root/"blind_daily.csv",parse_dates=["date"])
    stopped = schedule[schedule.arm.eq("plan_stop") & schedule.phase.eq("planned_pause")]
    date = str(stopped.date.iloc[len(stopped)//2].date())
    archive = COLD/"whole_face"/name/"frozen_forecast.npz"
    with np.load(archive,allow_pickle=False) as a:
        days = np.flatnonzero(a["dates"]==date)
    fit = read_json(OUTPUT/"folds"/"whole_face"/f"{name}.json")
    pred = PureForecast(archive,OUTPUT/fit["weights"],"cuda" if torch.cuda.is_available() else "cpu",days=days)
    day = int(days[0])
    packet = pred.packet(day)
    packet["observed_xy"] = np.empty((0,2))
    alternatives = ("plan_nominal","plan_stop")
    layers = [packet[f"{model}_{arm}_prob_any_xy"]*100 for model in ("stat","cnn") for arm in alternatives]
    norm = PowerNorm(gamma=.65,vmin=0,vmax=float(np.quantile(np.concatenate([v.ravel() for v in layers]),.999)))
    fig,axes = plt.subplots(2,3,figsize=(14,7.4),layout="constrained",gridspec_kw={"width_ratios":[1.3,1.3,1]})
    fig.suptitle(f"{name} 工作面  |  同一天的名义推进与计划停采\n{date}，模拟停采第 {len(stopped)//2+1} 天",fontsize=15,fontweight="bold")
    for i,(model,label,col) in enumerate((("stat","统计","prob_any_cd"),("cnn","CNN","cnn_prob_any"))):
        for j,arm in enumerate(alternatives):
            key = f"{model}_{arm}"
            ax = axes[i,j]
            packet["front_segments"] = pred.grids[arm].ends[day:day+1]
            pic = draw(ax,packet,packet[key+"_prob_any_xy"],norm,absolute=True)
            ax.set_title(("名义推进" if j==0 else "计划停采")+f"  ·  全域有震概率 {float(packet[key+'_prob_any']):.1%}",fontsize=10)
            if j==0:
                ax.set_ylabel(label+"\n横向位置 (m)")
            if i==1:
                ax.set_xlabel("推进方向 (m)")
        ax = axes[i,2]
        start,end = stopped.date.min(),stopped.date.max()
        for arm,l,c in zip(alternatives,("名义推进","计划停采"),("#345b80","#b74d28")):
            g = schedule[schedule.arm.eq(arm)&schedule.date.between(start-pd.Timedelta(days=12),end+pd.Timedelta(days=12))]
            ax.plot((g.date-start).dt.days,100*g[col],label=l,color=c,lw=2)
        ax.axvspan(-.5,13.5,color="#f3d3a2",alpha=.5,zorder=-1)
        ax.axvline(len(stopped)//2,ls=":",lw=1,color="#414141")
        ax.set(ylim=(0,100),ylabel="全域有震概率 (%)",title=label+" · 计划情景响应")
        if i==1:
            ax.set_xlabel("距计划停采首日（天）")
        ax.legend(fontsize=8,loc="upper right")
    cb = fig.colorbar(pic,ax=axes[:,:2].ravel().tolist(),location="bottom",shrink=.65,aspect=50,pad=.025,extend="max")
    cb.set_label("单个 5 m 网格当天至少发生一次目标事件的概率 (%)")
    fig.savefig(HERE/f"pause_probability_{name}.png",dpi=145,bbox_inches="tight")
    plt.close(fig)
    pred.at_state.cache_clear()


def main():
    HERE.mkdir(exist_ok=True)
    plt = plot_setup()
    for face in FACES:
        gallery(plt,face)
        for mode in ("rolling","cold"):
            daily(plt,face,mode)
        residual_plot(plt,face)
        pause_plot(plt,face)
    reliability_plot(plt)
    availability_plot(plt)
    print(f"Wrote maps to {HERE}",flush=True)


if __name__=="__main__":
    main()
