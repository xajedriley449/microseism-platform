"""批量生成六投影网格、逐窗保真度与无重叠的未来窗位置诊断。"""
import json
import tempfile
from pathlib import Path

import numpy as np
import gaussian_reference as g
from render_sixviews import render
from common import cli, csv_write, figure, load, plt, spans, stamp


LEGACY_SIGMA = (45, 30, 20, 0)


def legacy_fields(sample, edges, mask):
    previous = g.SIGMA
    try:
        g.SIGMA = dict(zip("XYZT", LEGACY_SIGMA))
        return g.window_fields(sample, edges, mask)
    finally:
        g.SIGMA = previous


def difference(value, reference):
    if value is None or reference is None:
        return None
    return value - reference


def save_grids(out, archive, edges, windows, arrays, args, horizon, step):
    meta = dict(source=archive.name, sigma=g.SIGMA, cell_m=args.cell, horizon_hours=horizon,
                step_hours=step, time_bin_hours=args.time_bin, mix=args.mix, channels=["count","energy"],
                array_order="window, channel, vertical, horizontal", timezone="Asia/Shanghai")
    np.savez_compressed(out/"window_grids.npz", metadata=json.dumps(meta),
                        start_hour=[r["start_hour"] for r in windows],
                        start_time=[r["start_time"] for r in windows],
                        split=[r["split"] for r in windows],
                        **{f"edges_{k}":v for k,v in edges.items()}, **arrays)


def plot_diagnostics(out, fidelity_rows, future_rows, edges, example, label):
    fig,ax=plt.subplots(2,1,figsize=(10,5.7),layout="constrained",sharex=True)
    for channel in g.CHANNELS:
        rows=[r for r in fidelity_rows if r["view"]=="XZ" and r["channel"]==channel]
        xx=np.array([r["start_time"] for r in rows],dtype="datetime64[m]")
        ax[0].plot(xx,[np.nan if r["relativeL1"] is None else r["relativeL1"] for r in rows],
                   lw=.8,alpha=.8,label=channel)
        rows=[r for r in future_rows if r["view"]=="XZ" and r["channel"]==channel]
        ax[1].plot(xx,[np.nan if r["gain"] is None else r["gain"] for r in rows],
                   lw=.7,alpha=.75,label=channel)
    ax[0].set(ylabel="Relative L1 change",title="XZ · within-window change")
    ax[1].axhline(0,color=".4",ls="--")
    ax[1].set(ylabel="Log-score gain (nat)",title="XZ · later nonoverlapping target",xlabel="Source window start")
    for a in ax:
        a.grid(alpha=.2)
        a.legend(frameon=False)
    figure(fig,out,"fig3_diagnostics")
    fig,ax=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    raw,smooth,_=example
    for k, channel in enumerate(g.CHANNELS):
        limit=max(raw["XZ"][k].max(),smooth["XZ"][k].max())
        for j, (title,collection) in enumerate([("Observed",raw),("Gaussian KDE",smooth)]):
            image=ax[k,j].pcolormesh(edges["X"],edges["Z"],np.log1p(collection["XZ"][k]),
                                     vmin=0,vmax=np.log1p(limit or 1),cmap="viridis")
            ax[k,j].set(title=f"{title} · {channel}",xlabel="X (m)",ylabel="Z (m)")
        fig.colorbar(image,ax=ax[k,:],label="log(1 + mass per cell)")
    fig.suptitle("XZ example · "+label)
    figure(fig,out,"fig4_xz_example")


def mixed_fields(sample, edges, mask, mix):
    raw,smooth,missing=g.window_fields(sample,edges,mask)
    if mix != 1:
        smooth={name: (1-mix)*raw[name] + mix*grid for name,grid in smooth.items()}
    return raw,smooth,missing


def main():
    p=cli(__doc__)
    p.add_argument("--sigma",nargs=4,type=float,default=(45,30,20,0),metavar=("X","Y","Z","T"))
    p.add_argument("--time-bin",type=float,default=1,help="小时")
    p.add_argument("--no-grids",action="store_true")
    p.add_argument("--mix",type=float,default=1,help="高斯场质量比例，剩余保留在原始事件格")
    p.add_argument("--bandwidth-json",type=Path,help="tune_bandwidth.py 输出的选参文件")
    p.add_argument("--png",action="store_true",help="导出每窗频次及能量六视图 PNG")
    p.add_argument("--raw-png",action="store_true",help="PNG 中同时显示原始落格")
    p.add_argument("--compare-default",action="store_true",help="在逐窗 CSV 中增加相对旧带宽的对比")
    p.add_argument("--png-limit",type=int,help="仅用于快速预览，限制输出 PNG 的窗口数")
    p.add_argument("--dpi",type=int,default=120)
    args=p.parse_args()
    if args.bandwidth_json:
        selected=json.loads(args.bandwidth_json.read_text(encoding="utf-8"))
        args.sigma=selected["sigma"]
        args.mix=selected["mix"]
    if not 0 <= args.mix <= 1 or args.dpi <= 0 or (args.png_limit is not None and args.png_limit < 1):
        p.error("mix 须在 0–1 内，dpi 须为正数")
    out=args.out
    g.SIGMA=dict(zip("XYZT",args.sigma))
    if any(not np.isfinite(v) or v<0 for v in args.sigma) or not np.isfinite(args.time_bin) or args.time_bin<=0:
        p.error("带宽须非负且有限；时间格长须为有限正数")
    win=json.loads((out/"window_choice.json").read_text())
    stride=json.loads((out/"step_choice.json").read_text())
    horizon,step=win["hours"],stride["hours"]
    if not horizon or not step or stride["horizon"]!=horizon or win["cell"]!=args.cell or stride["cell"]!=args.cell:
        p.error("先运行前两步，并保持格长和选择文件一致")
    if args.bandwidth_json and selected["protocol"] != [args.cell, horizon, step, args.time_bin]:
        p.error("带宽文件对应的格长、时窗、步长或时间箱不一致")
    days,events,edges,_,splits,polygons=load(args.archive,args.cell)
    edges["T"]=np.r_[np.arange(0,horizon,args.time_bin),horizon]
    mask=g.domain_mask(edges,polygons)
    windows=[]
    for split,(a,b) in splits.items():
        starts=np.arange(a,b-horizon+1,step)
        lo,hi=spans(events,starts,horizon)
        for start,i,j in zip(starts,lo,hi):
            windows.append(dict(split=split,start_hour=int(start),start_time=stamp(days,start),
                                end_time=stamp(days,start+horizon),lo=int(i),hi=int(j),
                                events=int(j-i),high_events=int(np.sum(events[i:j,-1]>=g.HIGH_ENERGY_J))))
    if not windows: p.error("没有完整窗口")
    csv_write(out/"windows.csv",windows)
    starts=np.array([w["start_hour"] for w in windows])
    def sample(w):
        points=events[w["lo"]:w["hi"]].copy()
        points[:,0]-=w["start_hour"]
        return dict(start=w["start_hour"]*60,end=(w["start_hour"]+horizon)*60,complete=True,
                    points=[[*p[:4], None if np.isnan(p[4]) else p[4]] for p in points])
    example_idx=max((i for i,w in enumerate(windows) if w["split"]=="calibration"),
                    key=lambda i:(windows[i]["high_events"],windows[i]["events"]))
    fidelities,future=[],[]
    if args.png:
        (out/"png").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        arrays={}
        if not args.no_grids:
            for name,(x,y) in g.VIEWS.items():
                for kind in ("raw","smooth"):
                    key=f"{kind}_{name}"
                    shape=(len(windows),2,len(edges[y])-1,len(edges[x])-1)
                    arrays[key]=np.lib.format.open_memmap(Path(tmp)/(key+".npy"),mode="w+",dtype="float32",shape=shape)
        for i,w in enumerate(windows):
            source=sample(w)
            fields=mixed_fields(source,edges,mask,args.mix)
            raw,smooth,missing=fields
            reference=legacy_fields(source,edges,mask) if args.compare_default else None
            if args.png and (args.png_limit is None or i < args.png_limit):
                render(out/"png",i,w,raw,smooth,edges,args.dpi,args.raw_png,args.sigma,args.mix)
            if i==example_idx: example=fields
            for name in g.VIEWS:
                if arrays:
                    arrays[f"raw_{name}"][i]=raw[name]
                    arrays[f"smooth_{name}"][i]=smooth[name]
                for k,c in enumerate(g.CHANNELS):
                    stats=g.fidelity(raw[name][k],smooth[name][k])
                    if reference is not None:
                        total=raw[name][k].sum()
                        old_l1=g.number(np.abs(raw[name][k]-reference[1][name][k]).sum()/total) if total else None
                        stats.update(defaultRelativeL1=old_l1,
                                     l1ImprovementVsDefault=difference(old_l1,stats["relativeL1"]))
                    fidelities.append(dict(window=i,start_time=w["start_time"],split=w["split"],view=name,channel=c,
                                           missing_energy=missing,**{k:v for k,v in stats.items() if not isinstance(v,dict)},
                                           rawTV=stats["rawShape"]["normalizedTV"],
                                           smoothTV=stats["smoothShape"]["normalizedTV"]))
            j=int(np.searchsorted(starts,w["start_hour"]+horizon))
            target=windows[j] if j<len(windows) and windows[j]["split"]==w["split"] else None
            pair=[source,sample(target)] if target else [source]
            for name in ("XY","XZ","YZ"):
                for k,c in enumerate(g.CHANNELS):
                    stats=g.future_scores(pair,[fields],edges,name,k)
                    if reference is not None:
                        old=g.future_scores(pair,[reference],edges,name,k)
                        stats.update(defaultGain=old["gain"], defaultHighEventGain=old["highEventGain"],
                                     gainImprovementVsDefault=difference(stats["gain"],old["gain"]),
                                     highEventGainImprovementVsDefault=difference(stats["highEventGain"],old["highEventGain"]))
                    future.append(dict(window=i,start_time=w["start_time"],split=w["split"],view=name,channel=c,
                                       target_start=target["start_time"] if target else "",
                                       target_end=target["end_time"] if target else "",**stats))
            if (i+1)%200==0: print(f"{i+1}/{len(windows)}",flush=True)
        if arrays:
            save_grids(out,args.archive,edges,windows,arrays,args,horizon,step)
            for array in arrays.values(): array._mmap.close()
    csv_write(out/"fidelity_by_window.csv",fidelities)
    csv_write(out/"future_by_window.csv",future)
    plot_diagnostics(out,fidelities,future,edges,example,windows[example_idx]["start_time"])
    print(f"Completed {len(windows)} windows")


if __name__=="__main__":
    main()
