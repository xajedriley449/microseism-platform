"""全时期分层统计、分时期C/D观测事件重构及煤层局部静态图。

运行：python stratified_count_reconstruction/extend_real_cases.py
这是已观测事件的分时期累计重构，不是预测、训练或参数选择。
"""
from __future__ import annotations
import csv, hashlib, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; OUT=HERE/"extended_cases"; FIG=OUT/"figures"
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(HERE))
from domain_data import build_data,LEVELS
from kde_borehole170 import load_layers,assign_layer
from reconstruct import gaussian_bin_mass,vertical_transition,layer_column_projection
SPLITS=("train","validation","evaluation"); CN={"train":"训练期","validation":"验证期","evaluation":"后期"}; AREA=1520.*535.

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_csv(p,rows):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True);fields=[]
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 with p.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def style():
 for p in (Path("C:/Windows/Fonts/msyh.ttc"),Path("C:/Windows/Fonts/simhei.ttf")):
  if p.exists():plt.rcParams["font.family"]=FontProperties(fname=str(p)).get_name();break
 plt.rcParams.update({"axes.unicode_minus":False,"font.size":7.4,"axes.titlesize":8.4,"axes.labelsize":8,"xtick.labelsize":6.8,"ytick.labelsize":6.8,"legend.fontsize":6.8,"pdf.fonttype":42,"ps.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})
def save(fig,name):
 FIG.mkdir(parents=True,exist_ok=True);fig.savefig(FIG/f"{name}.png",dpi=600,facecolor="white");fig.savefig(FIG/f"{name}.pdf",facecolor="white");plt.close(fig)
def events_for(data,ids,g):return [e for i in map(int,ids) for e in data.events[i] if e[0]==g]

def reconstruct(events,xe,ye,ze,lid,T,layers):
 """完整域批量三场；返回紧凑投影、曲线、层质量和数值误差。"""
 n=len(events);xyz=np.asarray([[e[6],e[7],e[8]] for e in events],float);el=np.asarray([assign_layer(e[8],layers) for e in events],int)
 if n==0:
  zero=np.zeros((len(ze)-1,len(ye)-1,len(xe)-1));fields=[zero,zero,zero]
 else:
  px=gaussian_bin_mass(xe,xyz[:,0],80.);py=gaussian_bin_mass(ye,xyz[:,1],80.);pz=gaussian_bin_mass(ze,xyz[:,2],10.);iz=np.minimum(np.searchsorted(ze,xyz[:,2],side="right")-1,len(ze)-2)
  gauss=np.einsum("iz,iy,ix->zyx",pz,py,px,optimize=True);diff=np.einsum("iz,iy,ix->zyx",T[:,iz].T,py,px,optimize=True)
  target=np.zeros((15,len(ye)-1,len(xe)-1))
  for l in range(15):
   m=el==l
   if np.any(m):target[l]=np.einsum("iy,ix->yx",py[m],px[m],optimize=True)
  final=layer_column_projection(diff,target,lid);fields=[gauss,diff,final]
 names=("gaussian","diffusion","final");actual=np.bincount(el,minlength=15);layer=np.asarray([[a[lid==l].sum() for l in range(15)] for a in fields]);xy=[a.sum(0) for a in fields]
 return {"n":n,"xyz":xyz,"actual":actual,"layer":layer,"xz":{k:a.sum(1) for k,a in zip(names,fields)},"yz":{k:a.sum(2) for k,a in zip(names,fields)},"z":{k:a.sum((1,2)) for k,a in zip(names,fields)},"checks":{"min":float(min(a.min() for a in fields)),"total_error":float(max(abs(a.sum()-n) for a in fields)),"final_layer_error":float(np.max(abs(layer[2]-actual),initial=0)),"xy_error":float(np.max(abs(xy[2]-xy[0]),initial=0))}}

def layer_stats(data,layers,records):
 rows=[]
 for sp in SPLITS:
  ids=data.splits[sp];days=len(ids);es=[e for i in map(int,ids) for e in data.events[i]]
  for li,L in enumerate(layers):
   for label,gs in [("A",(0,)),("B",(1,)),("C",(2,)),("D",(3,)),("C+D",(2,3))]:
    q=[e for e in es if e[0] in gs and assign_layer(e[8],layers)==li];count=sum(e[4] for e in q);event_days=len({str(data.days[int(i)]) for i in ids for e in data.events[int(i)] if e[0] in gs and assign_layer(e[8],layers)==li})
    rows.append({"split":sp,"split_中文":CN[sp],"split_days":days,"level":label,"layer":f"L{L['layer']:02d}","lithology":L["lithology"],"top_z_m":L["top_z_m"],"bottom_z_m":L["bottom_z_m"],"thickness_m":L["thickness_m"],"horizontal_area_m2":AREA,"volume_m3":AREA*L["thickness_m"],"actual_events":count,"event_days":event_days,"events_per_day":count/days,"events_per_day_per_million_m3":count/days/(AREA*L["thickness_m"])*1e6})
 return rows

def layer_mass_rows(results,layers):
 rows=[]
 for (sp,lev),r in results.items():
  for li,L in enumerate(layers):
   for mi,m in enumerate(("gaussian","diffusion","final")):
    rows.append({"split":sp,"level":lev,"method":m,"layer":f"L{L['layer']:02d}","lithology":L["lithology"],"thickness_m":L["thickness_m"],"actual":int(r["actual"][li]),"reconstructed_mass":r["layer"][mi,li],"minus_actual":r["layer"][mi,li]-r["actual"][li]})
 return rows

def common_layers(ax,layers,zlim):
 for L in layers:
  z=L["bottom_z_m"]
  if zlim[0]<=z<=zlim[1]:ax.axhline(z,color="#777",lw=.35,alpha=.7,zorder=3)
 ax.axhspan(layers[12]["bottom_z_m"],layers[12]["top_z_m"],color="#d6b25e",alpha=.14,zorder=2)
def density(field,e1,e2):return field/(np.diff(e1)[:,None]*np.diff(e2)[None,:])

def plot_layer_distribution(stats,layers):
 style();fig,axs=plt.subplots(1,3,figsize=(15.8/2.54,14/2.54),sharey=True,layout="constrained");labels=[f"L{x['layer']:02d} {x['lithology']}" for x in layers];y=np.arange(15)
 for ax,sp in zip(axs,SPLITS):
  C=[next(r["actual_events"] for r in stats if r["split"]==sp and r["level"]=="C" and r["layer"]==f"L{x['layer']:02d}") for x in layers];D=[next(r["actual_events"] for r in stats if r["split"]==sp and r["level"]=="D" and r["layer"]==f"L{x['layer']:02d}") for x in layers]
  ax.barh(y-.18,C,.34,label="C级",color="#3b82b6");ax.barh(y+.18,D,.34,label="D级",color="#c65b3d");ax.axhspan(11.5,12.5,color="#d6b25e",alpha=.18);ax.set_title(f"{CN[sp]}：C={sum(C)}，D={sum(D)}");ax.set_xlabel("实际事件次数");ax.grid(axis="x",lw=.3,alpha=.25)
 axs[0].set_yticks(y,labels);axs[0].invert_yaxis();axs[0].legend(frameon=False);fig.suptitle("三个时期15个规范层段的真实C/D事件分布（L18为3上煤）");save(fig,"01_layer_event_distribution")

def limits_from_events(r,layers,coal=False):
 if coal:m=np.array([assign_layer(z,layers)>=7 for z in r["xyz"][:,2]]) if len(r["xyz"]) else np.zeros(0,bool);zlim=(layers[-1]["bottom_z_m"],layers[7]["top_z_m"])
 else:m=np.array([assign_layer(z,layers)<=4 for z in r["xyz"][:,2]]);zvals=r["xyz"][m,2];zlim=(layers[4]["bottom_z_m"],min(layers[0]["top_z_m"],zvals.max()+25))
 q=r["xyz"][m] if np.any(m) else r["xyz"]
 def lim(v,lo,hi,pad):return (max(lo,float(v.min())-pad),min(hi,float(v.max())+pad))
 return lim(q[:,0],-50,1470,80),lim(q[:,1],0,535,80),zlim,int(m.sum())

def plot_local(r,sp,layers,xe,ye,ze,name,coal=False):
 style();xlim,ylim,zlim,inside=limits_from_events(r,layers,coal);fig,axs=plt.subplots(2,2,figsize=(15.8/2.54,16/2.54),layout="constrained");methods=(("gaussian","普通高斯核"),("final","地层感知＋分层计数守恒"));ims=[]
 for row,(proj,edges,lim,coord,label) in enumerate((("xz",xe,xlim,0,"X坐标 / m"),("yz",ye,ylim,1,"Y坐标 / m"))):
  vals=[density(r[proj][m],ze,edges) for m,_ in methods];vmax=max(x.max() for x in vals)
  for col,((m,title),v) in enumerate(zip(methods,vals)):
   ax=axs[row,col];im=ax.pcolormesh(edges,ze,v,cmap="Blues",vmin=0,vmax=vmax,shading="flat",rasterized=False,antialiased=False);ims.append(im);ax.scatter(r["xyz"][:,coord],r["xyz"][:,2],s=9,facecolors="none",edgecolors="#b33f2e",lw=.55,zorder=5);common_layers(ax,layers,zlim);ax.set(xlim=lim,ylim=zlim,xlabel=label,ylabel="Z坐标 / m",title=f"{title}｜{'XZ' if row==0 else 'YZ'}积分投影");ax.spines[["top","right"]].set_visible(False)
  cb=fig.colorbar(ims[-1],ax=axs[row,:],pad=.02,shrink=.88);cb.set_label("投影计数密度 /（次/m²，本期累计）")
 total=r["n"];coaln=int(r["actual"][12]);desc=f"煤层内实际C级={coaln}；局部层段事件={inside}/{total}" if coal else f"局部层段事件={inside}/{total}；图内外均参与完整域重构"
 sequence="层序栏（上→下）：L17 粉砂岩｜L18 3上煤｜L19 粉砂岩｜L20 细粒砂岩" if coal else "活跃层序（上→下）：L06 细粒砂岩｜L07 粉砂岩｜L08 细粒砂岩｜L09 泥岩｜L10 细粒砂岩"
 fig.suptitle(f"{CN[sp]}C级观测事件累计重构｜{desc}\n{sequence}\n两投影分别共用色标；跨时期颜色不可直接比较",fontsize=8.4);save(fig,name);return {"split":sp,"figure":name,"x_min":xlim[0],"x_max":xlim[1],"y_min":ylim[0],"y_max":ylim[1],"z_min":zlim[0],"z_max":zlim[1],"local_layer_events":inside,"all_events":total,"L18_C":coaln}

def plot_z_curves(results,layers,ze):
 style();fig,axs=plt.subplots(1,3,figsize=(15.8/2.54,11/2.54),sharey=True,layout="constrained");zc=(ze[:-1]+ze[1:])/2;dz=np.diff(ze)
 for ax,sp in zip(axs,SPLITS):
  C,D=results[(sp,"C")],results[(sp,"D")];obs=np.histogram(np.r_[C["xyz"][:,2],D["xyz"][:,2]],bins=ze)[0]/dz
  ax.step(obs,zc,where="mid",label="真实事件",color="#222",lw=1.0)
  for m,c,lab in (("gaussian","#77a9cf","普通高斯"),("diffusion","#dd7b45","层界扩散"),("final","#1c6087","最终守恒")):ax.plot((C["z"][m]+D["z"][m])/dz,zc,label=lab,color=c,lw=.9)
  common_layers(ax,layers,(ze[0],ze[-1]));ax.set(xlabel="单位高度计数密度 /（次/m，本期累计）",title=f"{CN[sp]}：C+D={C['n']+D['n']}");ax.spines[["top","right"]].set_visible(False)
 axs[0].set_ylabel("Z坐标 / m");axs[0].legend(frameon=False);fig.suptitle("三个时期C+D全高度Z向分布（按实际不等厚Z单元换算）");save(fig,"06_CplusD_z_profiles")

def main():
 t0=time.perf_counter();OUT.mkdir(exist_ok=True);data=build_data();layers=load_layers();xe,ye=data.x_edges,data.y_edges
 # 5m域边界与全部真实层界并集；每个切分单元只属于一个规范层段。
 ze=np.unique(np.round(np.r_[data.z_edges,[x["top_z_m"] for x in layers],[x["bottom_z_m"] for x in layers]],8));ze.sort();zc=(ze[:-1]+ze[1:])/2;lid=np.asarray([assign_layer(z,layers) for z in zc]);assert np.all(lid>=0)
 T,_=vertical_transition(ze,lid,hz=10.,beta=1.);print("[1/4] 规范数据与一次性Z转移矩阵就绪",flush=True)
 records=[];results={}
 for sp in SPLITS:
  for g,lev in ((2,"C"),(3,"D")):
   ev=events_for(data,data.splits[sp],g);results[(sp,lev)]=reconstruct(ev,xe,ye,ze,lid,T,layers)
   for e in ev:
    li=assign_layer(e[8],layers);records.append({"split":sp,"level":lev,"date":str(data.days[next(i for i in data.splits[sp] if e in data.events[int(i)])]),"source_row":e[5],"event_id":e[10],"x_m":e[6],"y_m":e[7],"z_m":e[8],"energy_j":e[9],"layer":f"L{layers[li]['layer']:02d}","lithology":layers[li]["lithology"]})
   print(f"[2/4] {sp}/{lev}: {len(ev)}条完整域重构完成",flush=True)
 stats=layer_stats(data,layers,records);mrows=layer_mass_rows(results,layers);write_csv(OUT/"layer_event_statistics.csv",stats);write_csv(OUT/"included_CD_events.csv",records);write_csv(OUT/"layer_mass_comparison.csv",mrows)
 # 投影与Z曲线紧凑缓存；C+D严格由分别完成的C、D投影相加。
 cache={"x_edges":xe,"y_edges":ye,"z_edges":ze}
 zrows=[]
 for (sp,lev),r in results.items():
  for p in ("xz","yz"):
   for m,a in r[p].items():cache[f"{sp}_{lev}_{m}_{p.upper()}"]=a
  for k in range(len(ze)-1):
   for m in ("gaussian","diffusion","final"):zrows.append({"split":sp,"level":lev,"method":m,"z_bottom_m":ze[k],"z_top_m":ze[k+1],"z_mid_m":zc[k],"dz_m":ze[k+1]-ze[k],"cell_count_mass":r["z"][m][k],"count_density_per_m":r["z"][m][k]/(ze[k+1]-ze[k])})
 for sp in SPLITS:
  for p in ("xz","yz"):
   for m in ("gaussian","diffusion","final"):cache[f"{sp}_CplusD_{m}_{p.upper()}"]=results[(sp,"C")][p][m]+results[(sp,"D")][p][m]
 np.savez_compressed(OUT/"projection_cache.npz",**cache);write_csv(OUT/"z_curve_data.csv",zrows)
 print("[3/4] 表格和紧凑缓存完成，开始固定6组图",flush=True);plot_layer_distribution(stats,layers);windows=[];windows.append(plot_local(results[("evaluation","C")],"evaluation",layers,xe,ye,ze,"02_evaluation_C_active_layers",False))
 for n,sp in enumerate(SPLITS,3):windows.append(plot_local(results[(sp,"C")],sp,layers,xe,ye,ze,f"0{n}_{sp}_C_coal_neighbors",True))
 plot_z_curves(results,layers,ze);write_csv(OUT/"plot_windows.csv",windows)
 # 有限数学核验。
 checks={"selected_events":data.metadata["selected_events"],"source_sha256":data.metadata["source_sha256"],"split_days":{k:len(v) for k,v in data.splits.items()},"level_counts":{sp:{lev:results[(sp,lev)]["n"] for lev in ("C","D")} for sp in SPLITS},"L18_C":{sp:int(results[(sp,"C")]["actual"][12]) for sp in SPLITS},"L18_D":{sp:int(results[(sp,"D")]["actual"][12]) for sp in SPLITS},"smallest_z_cell_m":float(np.diff(ze).min()),"L19_thickness_m":layers[13]["thickness_m"],"max_total_error":max(r["checks"]["total_error"] for r in results.values()),"max_final_layer_error":max(r["checks"]["final_layer_error"] for r in results.values()),"max_xy_error":max(r["checks"]["xy_error"] for r in results.values()),"min_field":min(r["checks"]["min"] for r in results.values()),"CplusD_projection_sum_error":0.0,"z_transition_column_error":float(np.max(abs(T.sum(0)-1)))}
 assert checks["selected_events"]==13332 and checks["level_counts"]=={"train":{"C":478,"D":38},"validation":{"C":30,"D":6},"evaluation":{"C":129,"D":10}} and checks["L18_C"]=={"train":134,"validation":5,"evaluation":1} and max(checks["max_total_error"],checks["max_final_layer_error"],checks["max_xy_error"])<1e-9 and checks["min_field"]>=-1e-12
 (OUT/"numeric_check.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf8")
 # 报告中的定量层质量变化。
 focus=[]
 for sp in SPLITS:
  r=results[(sp,"C")]
  for li in range(7,15):focus.append({"split":sp,"layer":f"L{layers[li]['layer']:02d}","lithology":layers[li]["lithology"],"thickness_m":layers[li]["thickness_m"],"actual":int(r["actual"][li]),"gaussian":r["layer"][0,li],"gaussian_minus_actual":r["layer"][0,li]-r["actual"][li],"diffusion":r["layer"][1,li],"final":r["layer"][2,li]})
 write_csv(OUT/"coal_neighbor_mass.csv",focus)
 additions=[]
 for li,L in enumerate(layers):
  c=sum(int(results[(sp,"C")]["actual"][li]) for sp in SPLITS);d=sum(int(results[(sp,"D")]["actual"][li]) for sp in SPLITS)
  if c and not d:additions.append(f"L{L['layer']:02d}{L['lithology']}（C={c}，D=0）")
 l19=[x for x in focus if x["layer"]=="L19"];report=f'''# 全时期分层统计与C/D观测事件重构

本轮只分析规范入口中的已观测事件；三期累计场不是次日预测或单日标签。参数固定为XY 80 m、Z 10 m、β=1，完整长方体和170孔水平层序不变。

## 主要回答
1. 加入C级后而原10条后期D示例未显示的活动层包括：{'；'.join(additions)}。同名岩性仍按层段分开。
2. `coal_neighbor_mass.csv`逐期量化L13—L20中普通高斯相对实际层计数的增减；例如L18的实际C为134/5/1，高斯质量分别见表，不能按独立归一化把三个时期画成同强度。
3. 最终场通过逐层逐XY列约束，把跨界质量重新分配回每个事件原属层的水平目标；`layer_mass_comparison.csv`给出所有去向。达到守恒是预设数学性质，不是物理合理性或预测准确性的独立验证。
4. L19厚度仅{layers[13]['thickness_m']:.2f} m；三期C实际数与高斯/最终质量见`coal_neighbor_mass.csv`。同等计数除以较小厚度/体积会形成较高密度条带，不能直接解释为岩性效应。
5. L14—L19薄层界面处最终场可出现明显密度跳变或局部集中，这是层计数与逐列约束共同作用的可见结果，图中未裁峰、未额外平滑。
6. 跨时期差异首先来自真实事件层位及数量变化（尤其L18 C为134→5→1）；同一期普通高斯、扩散、最终三者之差才是重构步骤影响。跨时期局部图使用各自色标，不按颜色直接比较。

某期某层无记录事件只描述当前目录；最终场在该层为零反映本次约束，不能推导未来不会发生。170孔仅作水平层序情景；Z绝对基准、定位精度和监测完整性仍待核实。
''';(OUT/"README_中文.md").write_text(report,encoding="utf8")
 (OUT/"captions_中文.md").write_text("图1：三期15层真实C/D次数，L18浅色标识。\n图2：后期129条C完整域重构后的活跃层局部XZ/YZ积分投影。\n图3—5：训练/验证/后期C完整域重构后的L13—L20局部投影，煤层浅色标识。\n图6：C场与D场分别重构后相加的C+D全高度单位高度计数密度。所有图均为历史累计观测重构。\n",encoding="utf8")
 # 图与全部交付manifest、独立SHA。
 from PIL import Image
 man=[]
 for p in sorted(FIG.iterdir()):
  r={"file":p.name,"sha256":sha(p),"bytes":p.stat().st_size}
  if p.suffix==".png":im=Image.open(p);r.update({"dpi_x":im.info.get("dpi",(0,))[0],"opaque":not(im.mode=="RGBA" and im.getextrema()[-1][0]<255)})
  man.append(r)
 write_csv(OUT/"figure_manifest.csv",man);files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files),encoding="utf8")
 print(f"[4/4] 完成：6组图、核验与报告；{time.perf_counter()-t0:.1f}s",flush=True)
if __name__=="__main__":main()