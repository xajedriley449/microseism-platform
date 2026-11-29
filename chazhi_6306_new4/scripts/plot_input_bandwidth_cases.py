"""只读已有案例NPZ，重绘带宽选择的三个代表日期；不训练、不推理、不生成KDE。"""
import sys,json,csv,math,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogFormatterSciNotation
from fouryear_data import build_data

BASE=ROOT/"results/input_bandwidth_selection_v1";OUT=BASE/"readable_cases"
DATES=("2022-07-08","2022-08-11","2022-08-12")
NN=(("RAW","raw",42),("输入 σXY=5 m","gaussian_5m",42),("输入 σXY=10 m","gaussian_10m",42),("输入 σXY=20 m","gaussian_20m",42),("输入 σXY=40 m","gaussian_40m",42),("输入 σXY=80 m","gaussian_80m",42))
KDE=tuple((f"KDE σXY={h} m\n共同 σZ=10 m",f"kde_{h}m","baseline") for h in (0,5,10,20,40,80))

def configure_font():
    for p in (Path(r"C:\Windows\Fonts\msyh.ttc"),Path(r"C:\Windows\Fonts\simhei.ttf")):
        if p.exists():
            fm.fontManager.addfont(p);name=fm.FontProperties(fname=p).get_name();matplotlib.rcParams.update({"font.family":name,"font.sans-serif":[name],"axes.unicode_minus":False});return name,str(p)
    matplotlib.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False});return "DejaVu Sans",None

def read_cases(name,seed):
    p=BASE/f"cases_{name}_seed{seed}.npz"
    if not p.exists():raise RuntimeError(f"缺少案例缓存: {p}")
    with np.load(p,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata_json"]));out={m["date"]:{"xy":z[m["array"]].copy(),"mu":float(m["mu_cd"])} for m in meta}
    return p,out

def local_window(data,events):
    xs=np.array([e[6] for e in events]);ys=np.array([e[7] for e in events]);step=5.
    x0=max(data.x_edges[0],math.floor((xs.min()-150)/step)*step);x1=min(data.x_edges[-1],math.ceil((xs.max()+150)/step)*step)
    y0=max(data.y_edges[0],math.floor((ys.min()-150)/step)*step);y1=min(data.y_edges[-1],math.ceil((ys.max()+150)/step)*step)
    return float(x0),float(x1),float(y0),float(y1)

def scale(fields):
    vmax=max(float(a.max()) for a in fields.values());positive_peak=[float(a.max()) for a in fields.values() if np.any(a>0)]
    if vmax<=0:return None,None
    return min(vmax*1e-4,min(positive_peak)*1e-2),vmax

def render(data,date,events,fields,labels,family,window,vmin,vmax,full):
    fig,axs=plt.subplots(2,3,figsize=(15.8,8.8),layout="constrained",facecolor="white");images=[]
    cmap=plt.get_cmap("YlOrRd").copy();cmap.set_bad("white");cmap.set_under("#fff7dc")
    norm=LogNorm(vmin=vmin,vmax=vmax) if vmax and vmax>0 else None
    x0,x1,y0,y1=window
    for j,(ax,(key,a)) in enumerate(zip(axs.flat,fields.items())):
        f=np.ma.masked_equal(a,0);im=ax.pcolormesh(data.x_edges,data.y_edges,f,cmap=cmap,norm=norm,shading="flat",rasterized=True);images.append(im)
        iy,ix=np.unravel_index(np.argmax(a),a.shape);px=(data.x_edges[ix]+data.x_edges[ix+1])/2;py=(data.y_edges[iy]+data.y_edges[iy+1])/2
        ax.scatter([px],[py],marker="x",s=42,c="black",linewidths=1.3,zorder=8)
        for n,e in enumerate(events,1):
            marker="o" if e[0]==2 else "^";ax.scatter([e[6]],[e[7]],marker=marker,s=50,facecolors="none",edgecolors="#1976d2",linewidths=1.4,zorder=9);ax.annotate(str(n),(e[6],e[7]),xytext=(4,4),textcoords="offset points",color="#0d47a1",fontsize=8,zorder=10)
        if full:ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor="#1565c0",linestyle="--",linewidth=1.2,zorder=7))
        else:
            ax.set_xlim(x0,x1);ax.set_ylim(y0,y1)
            if not (x0<=px<=x1 and y0<=py<=y1):ax.text(.02,.03,"全域最高点在窗外",transform=ax.transAxes,fontsize=8,color="#222",bbox={"facecolor":"white","alpha":.85,"edgecolor":"#777"},zorder=11)
        ax.set_aspect("equal",adjustable="box");ax.set_xlabel("X / m");ax.set_ylabel("Y / m");ax.set_title(f"{labels[key]}\n全域 μCD={a.sum():.4g} 次；max λXY={a.max():.3e} 次/格",fontsize=9)
    cbar=fig.colorbar(images[0],ax=axs,pad=.018,shrink=.96,format=LogFormatterSciNotation());cbar.set_label(f"C+D预测期望次数 / XY网格（对数色标）\n低于 {vmin:.2e} 为浅色；零值为白色")
    actual=int(sum(e[4] for e in events));kind="完整域" if full else "真实点周边局部窗"
    fig.suptitle(f"{date}  {family}  {kind}（真实C+D={actual}次；共同LogNorm {vmin:.2e}–{vmax:.2e} 次/格）",fontsize=12)
    fig.legend(handles=[Line2D([],[],marker="o",ls="",mfc="none",mec="#1976d2",label="真实C级"),Line2D([],[],marker="^",ls="",mfc="none",mec="#1976d2",label="真实D级"),Line2D([],[],marker="x",ls="",color="black",label="预测全域最大值"),Line2D([],[],color="#1565c0",ls="--",label="局部窗（仅全域图）")],loc="outside lower center",ncol=4,frameon=False)
    stem=("nn" if family.startswith("神经") else "kde")+("_full_" if full else "_local_")+date;p=OUT/f"{stem}.png";fig.savefig(p,dpi=200,facecolor="white");plt.close(fig);return p

def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);font,font_file=configure_font();data=build_data();idx={str(d):i for i,d in enumerate(data.days)}
    selection=json.loads((BASE/"bandwidth_selection.json").read_text(encoding="utf8"));sources={};sets={}
    for label,name,seed in NN+KDE:
        p,c=read_cases(name,seed);sources[name]=p.name;sets[name]=c
    manifest={"task_id":"input_bandwidth_readable_cases_v1","status":"plotting","source_selection":{"input":selection["selected_input_candidate"],"kde":selection["selected_kde_candidate"]},"font":{"family":font,"file":font_file},"training_runs":0,"forward_calls":0,"kde_field_generations":0,"dates":{},"source_npz":list(sources.values()),"files":[]}
    for date in DATES:
        i=idx[date];events=[e for e in data.events[i] if e[0] in (2,3)];window=local_window(data,events);all_fields={name:sets[name][date]["xy"] for _,name,_ in NN+KDE}
        for name,a in all_fields.items():
            if a.shape!=(len(data.y_edges)-1,len(data.x_edges)-1) or not np.isfinite(a).all() or (a<0).any():raise RuntimeError(f"数组无效: {name} {date}")
        vmin,vmax=scale(all_fields);labels={name:label for label,name,_ in NN+KDE};date_files=[]
        for specs,family in ((NN,"神经输入候选（监督标签未改变）"),(KDE,"KDE候选")):
            fields={name:all_fields[name] for _,name,_ in specs}
            date_files += [render(data,date,events,fields,labels,family,window,vmin,vmax,True),render(data,date,events,fields,labels,family,window,vmin,vmax,False)]
        manifest["files"] += [p.name for p in date_files];manifest["dates"][date]={"observed_CD":int(sum(e[4] for e in events)),"local_window_m":{"xmin":window[0],"xmax":window[1],"ymin":window[2],"ymax":window[3]},"shared_lognorm":{"vmin":vmin,"vmax":vmax,"unit":"expected C+D count per XY cell"},"panels":{name:{"mu_cd":float(a.sum()),"max_lambda_xy":float(a.max())} for name,a in all_fields.items()},"files":[p.name for p in date_files]}
    manifest["status"]="completed_and_stopped";manifest["elapsed_seconds"]=time.perf_counter()-start;(OUT/"plot_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
    (OUT/"README_中文.md").write_text("# 三个代表日期的可读带宽对照图\n\n仅从已有案例NPZ重绘，不训练、不推理、不生成KDE场，不修改预测值或带宽选择。每个日期分别输出神经输入与KDE候选的完整域和局部窗图；同一日期12个数组共用一个对数色标，日期间颜色不可直接比较绝对强度。零值为白色，低于vmin的正值为浅色；完整域蓝色虚框为局部窗，蓝色空心标记是真实C/D点，黑色×为预测全域最大值。颜色变得可见不代表预测精度改变，父目录旧线性色标图保留作绝对强度参照。\n",encoding="utf8")
    print("completed_and_stopped",OUT,"files",len(manifest["files"]),"font",font,flush=True)

if __name__=="__main__":main()