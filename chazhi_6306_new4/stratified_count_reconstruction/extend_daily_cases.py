"""代表日期单日真实C/D事件重构；不读取相邻日期或空间先验。"""
from __future__ import annotations
import csv,json,hashlib,sys,time
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/"extended_cases"/"daily_cases";FIG=OUT/"figures"
sys.path[:0]=[str(ROOT/"src"),str(HERE)]
from domain_data import build_data
from kde_borehole170 import load_layers,assign_layer
from reconstruct import vertical_transition
from extend_real_cases import reconstruct,write_csv,sha,density,common_layers
SPLITS=("train","validation","evaluation");CN={"train":"训练期","validation":"验证期","evaluation":"后期"}
def style():
 for p in (Path("C:/Windows/Fonts/msyh.ttc"),Path("C:/Windows/Fonts/simhei.ttf")):
  if p.exists():plt.rcParams["font.family"]=FontProperties(fname=str(p)).get_name();break
 plt.rcParams.update({"axes.unicode_minus":False,"font.size":7.3,"axes.titlesize":8.2,"axes.labelsize":8,"xtick.labelsize":6.7,"ytick.labelsize":6.7,"pdf.fonttype":42,"ps.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})
def split_of(i,data):return next(k for k,v in data.splits.items() if i in set(v))
def choose(data,layers):
 rows=[]
 for i,day in enumerate(data.days):
  C=[e for e in data.events[i] if e[0]==2];D=[e for e in data.events[i] if e[0]==3];lc=np.zeros(15,int);ld=np.zeros(15,int)
  for e in C:lc[assign_layer(e[8],layers)]+=e[4]
  for e in D:ld[assign_layer(e[8],layers)]+=e[4]
  rows.append({"date":str(day),"i":i,"split":split_of(i,data),"C":len(C),"D":len(D),"lc":lc,"ld":ld})
 def best(q,score):return min(q,key=lambda r:(-score(r),r["date"])) if q else None
 specs=[("训练期L18煤层C最多",[r for r in rows if r["split"]=="train"],lambda r:r["lc"][12]),("验证期L18煤层C最多",[r for r in rows if r["split"]=="validation"],lambda r:r["lc"][12]),("后期L18煤层唯一C事件日",[r for r in rows if r["split"]=="evaluation" and r["lc"][12]>0],lambda r:r["lc"][12]),("后期L08—L10 C合计最多",[r for r in rows if r["split"]=="evaluation"],lambda r:r["lc"][2:5].sum()),("全时期L18无C且L17+L19 C最多",[r for r in rows if r["lc"][12]==0 and r["lc"][11]+r["lc"][13]>0],lambda r:r["lc"][11]+r["lc"][13])]
 merged={};missing=[]
 for reason,q,score in specs:
  r=best(q,score)
  if r is None or score(r)<=0:missing.append(reason);continue
  if r["date"] not in merged:merged[r["date"]]={**r,"reasons":[]}
  merged[r["date"]]["reasons"].append(reason)
 return list(sorted(merged.values(),key=lambda r:r["date"])),missing
def limits(r,layers,active):
 if active:zlim=(layers[5]["bottom_z_m"],layers[1]["top_z_m"]);m=np.array([1<=assign_layer(z,layers)<=5 for z in r["xyz"][:,2]])
 else:zlim=(layers[-1]["bottom_z_m"],layers[7]["top_z_m"]);m=np.array([assign_layer(z,layers)>=7 for z in r["xyz"][:,2]])
 q=r["xyz"][m] if np.any(m) else r["xyz"];pad=80
 lim=lambda v,a,b:(max(a,float(v.min())-pad),min(b,float(v.max())+pad))
 return lim(q[:,0],-50,1470),lim(q[:,1],0,535),zlim,int(m.sum())
def plot_case(case,r,layers,xe,ye,ze,n):
 style();active=any("L08—L10" in x for x in case["reasons"]);xlim,ylim,zlim,inside=limits(r,layers,active);fig,axs=plt.subplots(2,2,figsize=(15.8/2.54,16/2.54),layout="constrained");methods=(("gaussian","普通高斯核"),("final","层界感知＋逐层逐列守恒"))
 for row,(proj,edges,lim,coord,xlab) in enumerate((("xz",xe,xlim,0,"X坐标 / m"),("yz",ye,ylim,1,"Y坐标 / m"))):
  vals=[density(r[proj][m],ze,edges) for m,_ in methods];vmax=max(a.max() for a in vals)
  for col,((m,title),a) in enumerate(zip(methods,vals)):
   ax=axs[row,col];im=ax.pcolormesh(edges,ze,a,cmap="Blues",vmin=0,vmax=vmax,shading="flat",rasterized=False,antialiased=False);ax.scatter(r["xyz"][:,coord],r["xyz"][:,2],s=15,facecolors="none",edgecolors="#b23b2a",lw=.75,zorder=5);common_layers(ax,layers,zlim);ax.set(xlim=lim,ylim=zlim,xlabel=xlab,ylabel="Z坐标 / m",title=f"{title}｜{'XZ' if row==0 else 'YZ'}积分投影");ax.spines[["top","right"]].set_visible(False)
  cb=fig.colorbar(im,ax=axs[row,:],pad=.02,shrink=.88);cb.set_label("当日重构投影计数密度 /（次/m²）")
 seq="L07粉砂岩｜L08细粒砂岩｜L09泥岩｜L10细粒砂岩｜L11中粒砂岩" if active else "L17粉砂岩｜L18 3上煤｜L19粉砂岩｜L20细粒砂岩"
 fig.suptitle(f"{case['date']} 单日C级真实事件重构｜全区C={case['C']}，L18 C={case['lc'][12]}\n局部层段事件={inside}/{case['C']}；图外事件仍参与完整域重构｜{seq}\n同日同投影共用色标；不同日期颜色不可直接比较",fontsize=8.3)
 FIG.mkdir(parents=True,exist_ok=True);name=f"{n:02d}_{case['date']}_daily_C";fig.savefig(FIG/f"{name}.png",dpi=600,facecolor="white");fig.savefig(FIG/f"{name}.pdf",facecolor="white");plt.close(fig);return name,(xlim,ylim,zlim,inside)
def main():
 t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);data=build_data();layers=load_layers();cases,missing=choose(data,layers)
 selection=[]
 for c in cases:
  row={"date":c["date"],"split":c["split"],"split_中文":CN[c["split"]],"selection_reasons":"；".join(c["reasons"]),"daily_C":c["C"],"daily_D":c["D"]}
  row.update({f"L{i+6:02d}_C":int(c["lc"][i]) for i in range(15)});row.update({f"L{i+6:02d}_D":int(c["ld"][i]) for i in range(15)});selection.append(row)
 write_csv(OUT/"case_selection.csv",selection);print(f"[1/4] 已冻结{len(cases)}个唯一日期",flush=True)
 ze=np.unique(np.round(np.r_[data.z_edges,[x["top_z_m"] for x in layers],[x["bottom_z_m"] for x in layers]],8));zc=(ze[:-1]+ze[1:])/2;lid=np.array([assign_layer(z,layers) for z in zc]);T,_=vertical_transition(ze,lid,hz=10,beta=1)
 events=[];mass=[];cache={"x_edges":data.x_edges,"y_edges":data.y_edges,"z_edges":ze};checks=[];captions=[]
 for n,c in enumerate(cases,1):
  rc={};
  for g,lev in ((2,"C"),(3,"D")):
   ev=[e for e in data.events[c["i"]] if e[0]==g];rc[lev]=reconstruct(ev,data.x_edges,data.y_edges,ze,lid,T,layers)
   for e in ev:
    li=assign_layer(e[8],layers);events.append({"date":c["date"],"split":c["split"],"level":lev,"source_row":e[5],"event_id":e[10],"x_m":e[6],"y_m":e[7],"z_m":e[8],"energy_j":e[9],"layer":f"L{layers[li]['layer']:02d}","lithology":layers[li]["lithology"]})
   for m,a in rc[lev]["xz"].items():cache[f"{c['date']}_{lev}_{m}_XZ"]=a
   for m,a in rc[lev]["yz"].items():cache[f"{c['date']}_{lev}_{m}_YZ"]=a
   for li,L in enumerate(layers):
    for mi,m in enumerate(("gaussian","diffusion","final")):mass.append({"date":c["date"],"level":lev,"layer":f"L{L['layer']:02d}","lithology":L["lithology"],"thickness_m":L["thickness_m"],"actual":int(rc[lev]["actual"][li]),"method":m,"mass":rc[lev]["layer"][mi,li],"minus_actual":rc[lev]["layer"][mi,li]-rc[lev]["actual"][li]})
  name,win=plot_case(c,rc["C"],layers,data.x_edges,data.y_edges,ze,n);captions.append(f"{name}：{c['date']}，{'；'.join(c['reasons'])}。仅使用当日完整域C事件；局部视窗不改变重构。")
  checks.append({"date":c["date"],"C_total_error":rc["C"]["checks"]["total_error"],"C_layer_error":rc["C"]["checks"]["final_layer_error"],"C_xy_error":rc["C"]["checks"]["xy_error"],"D_total_error":rc["D"]["checks"]["total_error"],"D_layer_error":rc["D"]["checks"]["final_layer_error"],"min_field":min(rc["C"]["checks"]["min"],rc["D"]["checks"]["min"])})
  print(f"[2/4] {c['date']}：C={c['C']} D={c['D']}完成",flush=True)
 write_csv(OUT/"daily_events.csv",events);write_csv(OUT/"daily_layer_mass.csv",mass);np.savez_compressed(OUT/"daily_projection_cache.npz",**cache);write_csv(OUT/"numeric_checks.csv",checks);(OUT/"captions_中文.md").write_text("\n".join(captions)+"\n",encoding="utf8")
 # 直接回答煤层质量交换；最终层质量等于当日实际是构造约束，不作为物理验证。
 coal=[r for r in mass if r["level"]=="C" and r["layer"]=="L18"]
 lines=[]
 for c in cases:
  q={r["method"]:r for r in coal if r["date"]==c["date"]};lines.append(f"- {c['date']}：L18实际{q['final']['actual']}次；普通高斯{q['gaussian']['mass']:.6f}次（变化{q['gaussian']['minus_actual']:+.6f}），扩散场{q['diffusion']['mass']:.6f}次，最终{q['final']['mass']:.6f}次。")
 report="# 代表日期单日真实事件重构\n\n每组严格使用该自然日00:00—次日00:00的完整域事件；不使用相邻日或训练先验。80 m/10 m/β=1固定。\n\n## L18煤层逐日质量\n"+"\n".join(lines)+"\n\n最终场逐层计数一致是预设约束；它展示如何消除跨层质量，但不构成物理合理性或预测准确性的独立验证。薄层高密度条带、界面跳变和层内铺展仍应从图形判断。某日某层无事件不代表未来不会发生。170孔水平层序、Z基准、定位精度和监测完整性均仍待核实。\n"
 if missing:report+="\n未找到的选样类型："+"；".join(missing)+"。\n"
 (OUT/"README_中文.md").write_text(report,encoding="utf8")
 finite=max(max(abs(float(r[k])) for k in ("C_total_error","C_layer_error","C_xy_error","D_total_error","D_layer_error")) for r in checks);assert finite<1e-9 and min(float(r["min_field"]) for r in checks)>=-1e-12
 audit={"unique_cases":len(cases),"selection_reasons":5-len(missing),"event_rows":len(events),"max_conservation_error":finite,"nonnegative":True,"CplusD_definition":"separate C and D fields then add; no pooled projection","missing_reasons":missing};(OUT/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf8")
 files=sorted(x for x in OUT.rglob("*") if x.is_file() and x.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("".join(f"{sha(x)}  {x.relative_to(OUT).as_posix()}\n" for x in files),encoding="utf8");print(f"[4/4] daily_cases完成，{time.perf_counter()-t:.1f}s",flush=True)
if __name__=="__main__":main()