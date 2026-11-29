"""只读缓存：validation冻结80/90面积预算并迁移到历史evaluation。"""
from __future__ import annotations

import calendar, csv, hashlib, json, sys, time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "pdf.fonttype": 42})

from domain_data import build_data
from xy_grid_ab_reference import ab_reference, rectangle_distance
from xy_coverage_budget_transfer import calibrate, event_rank, month_draws, select_k, tie_bounds

TITLE = "XY覆盖目标反求面积：验证期冻结80/90预算后迁移"
OUT = ROOT / "results/xy_coverage_budget_transfer_v1"
FIG = OUT / "figures"
PLAN = ROOT / ".ai-bridge/current-plan.md"
SOURCE = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
GRID_CACHE = ROOT / "results/xy_hotspot_decoder_v1/prediction_cache/new_fields.npz"
B0_CACHE = ROOT / "results/xy_plan_spatial_review_v1/prediction_cache/b0_fields.npz"
GRID_CKPT = ROOT / "results/xy_hotspot_decoder_v1/checkpoints/grid_best.pt"
B0_CKPT = ROOT / "results/history_preserving_xy_residual_v1/checkpoints/best.pt"
FIXED_DATES = ("2022-09-25", "2023-04-17", "2023-06-09", "2023-09-10")
SCENARIOS = ("5pct", "validation80", "validation90")


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
def write_csv(path, rows):
    rows = list(rows); fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
def months(start, end):
    out=[]; y,m=start.year,start.month
    while (y,m) <= (end.year,end.month): out.append(f"{y:04d}-{m:02d}"); m+=1; y+=(m-1)//12; m=(m-1)%12+1
    return out


def main():
    started=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(exist_ok=True)
    protected=[SOURCE,DOMAIN,PLAN,GRID_CACHE,B0_CACHE,GRID_CKPT,B0_CKPT]
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    plan_hash=sha(PLAN)
    protocol={"title":TITLE,"plan_hash":plan_hash,"output":"results/xy_coverage_budget_transfer_v1",
              "methods":["grid","B0","H_AB"],"targets":[.8,.9],"calibration_split":"validation only",
              "grid_checkpoint_epoch":18,"B0_checkpoint_epoch":21,
              "grid_cache":str(GRID_CACHE.relative_to(ROOT)),"B0_cache":str(B0_CACHE.relative_to(ROOT)),
              "training_runs":0,"optimizer_steps":0,"backward_calls":0,"neural_forward_samples":0}
    dump(OUT/"protocol.json",protocol); dump(OUT/"source_cache_manifest.json",{"protected_before":before})
    data=build_data(); g=np.load(GRID_CACHE); b=np.load(B0_CACHE)
    if not np.array_equal(g["ids"],b["ids"]): raise RuntimeError("grid/B0缓存日期不一致")
    ids=[int(x) for x in g["ids"]]; gm={i:g["grid"][j].astype(float) for j,i in enumerate(ids)}; bm={i:b["B0"][j].astype(float) for j,i in enumerate(ids)}
    needed=sorted({int(i) for s in ("validation","evaluation") for i in data.splits[s] if data.counts[i,2:4].sum()>0}|{int(np.where(data.days==d)[0][0]) for d in FIXED_DATES})
    if set(needed)-set(ids): raise RuntimeError("缓存缺日期")
    fields={m:{} for m in ("grid","B0","H_AB")}
    for i in needed:
        fields["grid"][i]=gm[i]/gm[i].sum(); fields["B0"][i]=bm[i]/bm[i].sum(); fields["H_AB"][i]=ab_reference(data.counts,i,data.areas)[0]
    events=[]
    for split in ("validation","evaluation"):
        for i in map(int,data.splits[split]):
            for e in data.events[i]:
                group,_,y,x,_,source_row,cx,cy,*_=e
                if group>=2: events.append({"split":split,"month":str(data.days[i])[:7],"date":str(data.days[i]),"day_index":i,"source_row":str(source_row),"level":"ABCD"[group],"y":int(y),"x":int(x),"cx":float(cx),"cy":float(cy)})
    validation=[e for e in events if e["split"]=="validation"]
    selection=calibrate(validation,fields)
    selection_rows=[]; ncell=data.areas.size
    for method in fields:
        for target in (.8,.9):
            q=selection[method][target]; selection_rows.append({"method":method,"target":target,**q,"domain_cells":ncell,"domain_area_m2":ncell*25,"area_fraction":q["K"]/ncell,
                "cache_sha256":sha(GRID_CACHE if method=="grid" else B0_CACHE) if method!="H_AB" else "analytic_fixed_protocol","source_sha256":sha(SOURCE)})
    write_csv(OUT/"selection_validation.csv",selection_rows)
    frozen={"plan_hash":plan_hash,"rule":"validation ranks only; K=kth order statistic; no evaluation labels", "selection":selection_rows}
    dump(OUT/"selection_validation.json",frozen); frozen_hash=sha(OUT/"selection_validation.json")

    rows=[]
    for e in events:
        i=e["day_index"]
        for method in fields:
            p=fields[method][i]; rank=event_rank(p,e["y"],e["x"]); lo,hi=tie_bounds(p,e["y"],e["x"])
            budgets={"5pct":int(np.floor(.05*ncell)),"validation80":selection[method][.8]["K"],"validation90":selection[method][.9]["K"]}
            for scenario,k in budgets.items():
                mask=select_k(p,k)
                rows.append({**{x:e[x] for x in ("split","month","date","source_row","level")},"method":method,"scenario":scenario,
                    "target":.05 if scenario=="5pct" else .8 if scenario.endswith("80") else .9,"rank_1based":rank,"K":k,"area_m2":k*25,"area_fraction":k/ncell,
                    "hit":int(rank<=k),"hit_lower":int(lo>=0 and hi<=k),"hit_upper":int(lo<k),"tie_rank_lower_0based":lo,"tie_rank_upper_1based":hi,
                    "distance_m":rectangle_distance(e["cx"],e["cy"],mask,data.x_edges,data.y_edges),"probability":float(p[e["y"],e["x"]]),"xy_nll":float(-np.log(max(p[e["y"],e["x"]],1e-300)))})
    if len(rows)!=1575: raise RuntimeError(f"逐事件行数错误 {len(rows)}")
    write_csv(OUT/"event_diagnostics.csv",rows)

    metrics=[]
    for split in ("validation","evaluation"):
      for level in ("CD","C","D"):
       for method in fields:
        for scenario in SCENARIOS:
         q=[r for r in rows if r["split"]==split and r["method"]==method and r["scenario"]==scenario and (level=="CD" or r["level"]==level)]
         d=np.array([r["distance_m"] for r in q]); miss=np.array([not r["hit"] for r in q])
         coverage=float(np.mean([r["hit"] for r in q])); target=.05 if scenario=="5pct" else .8 if scenario.endswith("80") else .9
         metrics.append({"split":split,"level":level,"method":method,"scenario":scenario,"events":len(q),"K":q[0]["K"],"area_m2":q[0]["area_m2"],"area_fraction":q[0]["area_fraction"],"target":target,"target_reached":int(coverage>=target),"hits":sum(r["hit"] for r in q),"misses":sum(not r["hit"] for r in q),"coverage":coverage,"xy_nll":float(np.mean([r["xy_nll"] for r in q])),"distance_mean_m":float(d.mean()),"distance_median_m":float(np.median(d)),"distance_p90_m":float(np.percentile(d,90)),"miss_distance_mean_m":float(d[miss].mean()) if miss.any() else "NA"})
    write_csv(OUT/"metrics_transfer.csv",metrics)
    write_csv(OUT/"fixed_budget_comparison.csv",[r for r in metrics if r["level"]=="CD"])

    emonths=months(date(2023,1,1),date(2024,1,18)); draws,digest=month_draws(emonths,1000,42)
    month_manifest=[]
    for m in emonths: month_manifest.append({"split":"evaluation","month":m,"events":len({r["source_row"] for r in rows if r["split"]=="evaluation" and r["month"]==m})})
    write_csv(OUT/"month_manifest.csv",month_manifest)
    intervals=[]
    def stat(sample, column, percentile=False):
        if not sample:return np.nan
        v=np.array([r[column] for r in sample],float)
        return float(np.percentile(v,90) if percentile else v.mean())
    for scenario in ("validation80","validation90"):
      for method in fields:
       base=[r for r in rows if r["split"]=="evaluation" and r["scenario"]==scenario and r["method"]==method]
       for metric,col in (("coverage","hit"),("distance_mean","distance_m"),("distance_p90","distance_m")):
        vals=[]; zero=0
        for draw in draws:
            sample=[r for m in draw for r in base if r["month"]==m]
            if not sample: zero+=1; vals.append(np.nan)
            else: vals.append(stat(sample,col,metric=="distance_p90"))
        valid=np.array(vals)[np.isfinite(vals)]; point=stat(base,col,metric=="distance_p90"); lo,med,hi=np.quantile(valid,[.025,.5,.975])
        intervals.append({"comparison":method,"scenario":scenario,"metric":metric,"point_estimate":point,"ci_low":lo,"bootstrap_median":med,"ci_high":hi,"zero_event_resamples":zero,"valid_resamples":len(valid)})
      for ref in ("B0","H_AB"):
       for metric,col in (("coverage","hit"),("distance_mean","distance_m"),("distance_p90","distance_m")):
        a=[r for r in rows if r["split"]=="evaluation" and r["scenario"]==scenario and r["method"]=="grid"]; z=[r for r in rows if r["split"]=="evaluation" and r["scenario"]==scenario and r["method"]==ref]
        amap={r["source_row"]:r for r in a}; zmap={r["source_row"]:r for r in z}; vals=[]
        for draw in draws:
            ss=[s for m in draw for s in amap if amap[s]["month"]==m]
            if not ss: vals.append(np.nan); continue
            av=np.array([amap[s][col] for s in ss]); zv=np.array([zmap[s][col] for s in ss]); vals.append((np.percentile(av,90)-np.percentile(zv,90)) if metric=="distance_p90" else float(np.mean(av-zv)))
        valid=np.array(vals)[np.isfinite(vals)]; av=np.array([r[col] for r in a]); zv=np.array([r[col] for r in z]); point=(np.percentile(av,90)-np.percentile(zv,90)) if metric=="distance_p90" else float(np.mean(av-zv)); lo,med,hi=np.quantile(valid,[.025,.5,.975])
        intervals.append({"comparison":f"grid-{ref}","scenario":scenario,"metric":metric,"point_estimate":point,"ci_low":lo,"bootstrap_median":med,"ci_high":hi,"zero_event_resamples":int(np.isnan(vals).sum()),"valid_resamples":len(valid)})
    write_csv(OUT/"paired_intervals.csv",intervals)

    figure_index=[]
    for day in FIXED_DATES:
        i=int(np.where(data.days==day)[0][0]); vmax=max(fields[m][i].max() for m in fields); fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
        future=[e for e in events if e["day_index"]==i]
        for ax,method in zip(axes,fields):
            p=fields[method][i]; ax.imshow(p,origin="lower",extent=[data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]],interpolation="nearest",aspect="equal",vmin=0,vmax=vmax)
            ks=[int(np.floor(.05*ncell)),selection[method][.8]["K"],selection[method][.9]["K"]]
            for k,c,l in zip(ks,("white","orange","red"),("5%面积","验证80%目标预算","验证90%目标预算")):
                ax.contour(select_k(p,k).astype(float),[.5],colors=c,linewidths=.7,origin="lower",extent=[data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]])
                ax.plot([],[],c=c,label=f"{l}: {k*25:.0f}m²")
            for e in future: ax.scatter(e["cx"],e["cy"],marker="x",c="cyan" if e["level"]=="C" else "lime",s=35)
            day_rows=[r for r in rows if r["date"]==day and r["method"]==method]
            hits=[sum(r["scenario"]==sc and r["hit"] for r in day_rows) for sc in SCENARIOS]
            denominator=len(future)
            ax.set_title(f"{method} | 当日命中 5%/验证80/验证90={hits[0]}/{hits[1]}/{hits[2]}（n={denominator}）"); ax.legend(fontsize=6,loc="upper right")
        fig.suptitle(day+"；完整域；预算仅由validation冻结，真实点不参与选区")
        png,pdf=FIG/f"spatial_{day}.png",FIG/f"spatial_{day}.pdf"; fig.savefig(png,dpi=180);fig.savefig(pdf);plt.close(fig)
        figure_index.append({"kind":"fixed_spatial","date":day,"png":str(png.relative_to(OUT)),"pdf":str(pdf.relative_to(OUT))})
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for method in fields:
        q=[r for r in metrics if r["split"]=="evaluation" and r["level"]=="CD" and r["method"]==method]; axes[0].plot([r["area_m2"] for r in q],[r["coverage"] for r in q],"o-",label=method)
        d=np.sort([r["distance_m"] for r in rows if r["split"]=="evaluation" and r["method"]==method and r["scenario"]=="validation80"]); axes[2].plot(d,np.arange(1,len(d)+1)/len(d),label=method)
    axes[0].set_title("面积-后期覆盖");axes[0].set_xlabel("m²");axes[0].legend();
    for method in fields:
        r=next(x for x in metrics if x["split"]=="evaluation" and x["level"]=="CD" and x["method"]==method and x["scenario"]=="5pct");axes[1].bar(method,r["coverage"])
    axes[1].set_title("固定5%后期覆盖");axes[2].set_title("验证80%预算：后期距离CDF");axes[2].set_xlabel("m");axes[2].legend()
    png,pdf=FIG/"summary.png",FIG/"summary.pdf";fig.savefig(png,dpi=180);fig.savefig(pdf);plt.close(fig);figure_index.append({"kind":"summary","date":"all","png":str(png.relative_to(OUT)),"pdf":str(pdf.relative_to(OUT))});write_csv(OUT/"figure_index.csv",figure_index)

    days={s:len(data.splits[s]) for s in ("validation","evaluation")}; resource=[{"method":m,"scenario":sc,"split":s,"calendar_days":days[s],"daily_area_m2":next(r for r in metrics if r["split"]==s and r["level"]=="CD" and r["method"]==m and r["scenario"]==sc)["area_m2"],"area_day_m2_days":next(r for r in metrics if r["split"]==s and r["level"]=="CD" and r["method"]==m and r["scenario"]==sc)["area_m2"]*days[s],"note":"资源规模；非实际工作量或假阳性事件数"} for m in fields for sc in SCENARIOS for s in days];write_csv(OUT/"calendar_resource_scale.csv",resource)
    after={str(p.relative_to(ROOT)):sha(p) for p in protected}; checks={"status":"completed_and_stopped","title":TITLE,"plan_hash":plan_hash,"selection_validation_sha256":frozen_hash,"selection_written_before_evaluation":True,"training_runs":0,"optimizer_steps":0,"backward_calls":0,"neural_forward_samples":0,"cache_ids":len(ids),"required_ids":len(needed),"events":len(events),"event_rows":len(rows),"validation_events":len(validation),"evaluation_events":len(events)-len(validation),"bootstrap_hash":digest,"calendar_days":days,"old_files_unchanged":before==after,"promotion_default":False}
    dump(OUT/"numeric_checks.json",checks);dump(OUT/"runtime.json",{"seconds":time.perf_counter()-started,"device":"CPU","cuda_initialized":False});dump(OUT/"completion.json",checks)
    cd={(r["method"],r["scenario"],r["split"]):r for r in metrics if r["level"]=="CD"}
    text=[f"# {TITLE}","","状态：`completed_and_stopped`。仅复用冻结预测缓存；训练、optimizer、backward、神经前向均为0。预算只由validation 36事件校准并先落盘冻结，未用后期真值调预算。",""]
    for m in fields:
        a,b=selection[m][.8],selection[m][.9]; text.append(f"- {m}验证80/90目标：K={a['K']}/{b['K']}格，面积={a['area_m2']:.0f}/{b['area_m2']:.0f}m²，验证命中={a['validation_hits']}/36、{b['validation_hits']}/36。")
        for sc in ("validation80","validation90"):
            r=cd[(m,sc,"evaluation")];text.append(f"  - 冻结迁移{sc[-2:]}：后期命中{r['hits']}/139，覆盖{r['coverage']:.4f}，漏点{r['misses']}，距离均值/中位/P90={r['distance_mean_m']:.2f}/{r['distance_median_m']:.2f}/{r['distance_p90_m']:.2f}m。")
    text += ["","这些目标是评价情景，不是工程容差或覆盖保证。validation既用于模型选择又用于本次面积校准，不是独立校准集；evaluation已多次回顾。纯位置场不能判断哪一天发生CD，每个日历日都会产生同面积选区。较大覆盖所需面积是否可接受不由本任务代替用户判断。"]
    (OUT/"README_中文.md").write_text("\n".join(text)+"\n",encoding="utf8")
    files=[p for p in OUT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt"];(OUT/"SHA256SUMS.txt").write_text("\n".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}" for p in sorted(files))+"\n",encoding="utf8")
    print(json.dumps(checks,ensure_ascii=False))

if __name__=="__main__": main()