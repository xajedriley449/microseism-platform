"""冻结单日案例的G/T/S重构与24个Z扰动敏感性比较。"""
from __future__ import annotations
import csv,json,sys,time
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;DAILY=HERE/"extended_cases"/"daily_cases";OUT=HERE/"extended_cases"/"daily_method_comparison";FIG=OUT/"figures"
sys.path[:0]=[str(ROOT/"src"),str(HERE)]
from domain_data import build_data
from kde_borehole170 import load_layers,assign_layer
from reconstruct import gaussian_bin_mass,vertical_transition,layer_column_projection
from extend_real_cases import write_csv,sha,density,common_layers
DATES=("2021-03-20","2021-03-25","2022-08-08","2023-06-30","2023-07-05");METHODS=("G","T","S");DELTAS=(-1.,-.25,-.05,.05,.25,1.)
TARGETS=(("2021-03-25","2191"),("2021-03-25","2193"),("2022-08-08","4486"),("2023-06-30","8597"))
def style():
 for p in (Path("C:/Windows/Fonts/msyh.ttc"),Path("C:/Windows/Fonts/simhei.ttf")):
  if p.exists():plt.rcParams["font.family"]=FontProperties(fname=str(p)).get_name();break
 plt.rcParams.update({"axes.unicode_minus":False,"font.size":7.2,"axes.titlesize":8,"axes.labelsize":7.8,"xtick.labelsize":6.6,"ytick.labelsize":6.6,"legend.fontsize":6.6,"pdf.fonttype":42,"ps.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})
def save(fig,name):FIG.mkdir(parents=True,exist_ok=True);fig.savefig(FIG/f"{name}.png",dpi=600,facecolor="white");fig.savefig(FIG/f"{name}.pdf",facecolor="white");plt.close(fig)
def build(events,xe,ye,ze,lid,T,layers,xy_cache):
 n=len(events);xyz=np.asarray([[e[6],e[7],e[8]] for e in events]);el=np.asarray([assign_layer(e[8],layers) for e in events]);px=np.stack([xy_cache[e[5]][0] for e in events]);py=np.stack([xy_cache[e[5]][1] for e in events]);pz=gaussian_bin_mass(ze,xyz[:,2],10.);iz=np.minimum(np.searchsorted(ze,xyz[:,2],side="right")-1,len(ze)-2)
 G=np.einsum("iz,iy,ix->zyx",pz,py,px,optimize=True);pt=pz.copy()
 for i,l in enumerate(el):pt[i,lid!=l]=0;pt[i]/=pt[i].sum()
 TT=np.einsum("iz,iy,ix->zyx",pt,py,px,optimize=True);diff=np.einsum("iz,iy,ix->zyx",T[:,iz].T,py,px,optimize=True);target=np.zeros((15,len(ye)-1,len(xe)-1))
 for l in range(15):
  m=el==l
  if np.any(m):target[l]=np.einsum("iy,ix->yx",py[m],px[m],optimize=True)
 S=layer_column_projection(diff,target,lid);return {"G":G,"T":TT,"S":S},xyz,el,iz
def metrics(date,fields,xyz,el,iz,ze,lid,layers):
 rows=[];zc=(ze[:-1]+ze[1:])/2;dz=np.diff(ze)
 actual=np.bincount(el,minlength=15)
 for li,L in enumerate(layers):
  ev=el==li
  for m,f in fields.items():
   z=f.sum((1,2));q=z[lid==li];mass=q.sum();shape=mass>0 and actual[li]>0
   P=q/mass if shape else None;U=dz[lid==li]/L["thickness_m"]
   raw=float(xyz[ev,2].mean()) if np.any(ev) else "NA";grid=float(zc[iz[ev]].mean()) if np.any(ev) else "NA";mean=float((q*zc[lid==li]).sum()/mass) if shape else "NA"
   rows.append({"date":date,"layer":f"L{L['layer']:02d}","lithology":L["lithology"],"thickness_m":L["thickness_m"],"actual":int(actual[li]),"method":m,"mass":mass,"minus_actual":mass-actual[li],"raw_event_mean_z_m":raw,"grid_center_event_mean_z_m":grid,"field_mean_z_m":mean,"field_minus_raw_mean_m":mean-raw if shape else "NA","field_minus_grid_mean_m":mean-grid if shape else "NA","TV_uniform":.5*np.abs(P-U).sum() if shape else "NA"})
 return rows
def differences(date,fields):
 n=next(iter(fields.values())).sum();return [{"date":date,"method_a":a,"method_b":b,"half_L1_count_mass":.5*np.abs(fields[a]-fields[b]).sum(),"normalized_TV":.5*np.abs(fields[a]-fields[b]).sum()/n} for a,b in (("G","T"),("G","S"),("T","S"))]
def cloud(date,fields,xyz,layers,xe,ye,ze,name,active=False):
 style();zlim=(layers[5]["bottom_z_m"],layers[1]["top_z_m"]) if active else (layers[-1]["bottom_z_m"],layers[7]["top_z_m"]);m=np.array([(1<=assign_layer(z,layers)<=5) if active else assign_layer(z,layers)>=7 for z in xyz[:,2]]);q=xyz[m] if m.any() else xyz;lim=lambda v,a,b:(max(a,float(v.min())-80),min(b,float(v.max())+80));xlim=lim(q[:,0],-50,1470);ylim=lim(q[:,1],0,535);fig,axs=plt.subplots(3,2,figsize=(15.8/2.54,20/2.54),layout="constrained")
 for col,(proj,edges,coord,xlab) in enumerate(((1,xe,0,"X坐标 / m"),(2,ye,1,"Y坐标 / m"))):
  vals=[density(fields[m].sum(proj),ze,edges) for m in METHODS];vmax=max(x.max() for x in vals)
  for row,(m,a) in enumerate(zip(METHODS,vals)):
   ax=axs[row,col];im=ax.pcolormesh(edges,ze,a,cmap="Blues",vmin=0,vmax=vmax,shading="flat",rasterized=False,antialiased=False);ax.scatter(xyz[:,coord],xyz[:,2],s=14,facecolors="none",edgecolors="#b23b2a",lw=.7,zorder=5);common_layers(ax,layers,zlim);ax.set(xlim=xlim if col==0 else ylim,ylim=zlim,xlabel=xlab,ylabel="Z坐标 / m",title=f"{m}｜{'XZ' if col==0 else 'YZ'}积分投影");ax.spines[["top","right"]].set_visible(False)
  fig.colorbar(im,ax=axs[:,col],pad=.015,shrink=.82,label="当日投影计数密度 /（次/m²）")
 fig.suptitle(f"{date} 单日C级G/T/S比较｜三方法同投影共用色标\n层名按实际高度：L17粉砂岩、L18 3上煤、L19粉砂岩、L20细粒砂岩" if not active else f"{date} 单日C级G/T/S比较｜L07—L11活跃层；三方法同投影共用色标",fontsize=8.5);save(fig,name)
def curve_figure(original,ze,layers):
 style();fig,axs=plt.subplots(1,2,figsize=(15.8/2.54,10/2.54),sharey=True,layout="constrained");zc=(ze[:-1]+ze[1:])/2;dz=np.diff(ze)
 for ax,date in zip(axs,("2022-08-08","2023-06-30")):
  f,xyz=original[date][0],original[date][1]
  for m,c in zip(METHODS,("#777","#2f8bba","#d65f36")):ax.plot(f[m].sum((1,2))/dz,zc,label=m,color=c,lw=1)
  ax.axhline(xyz[0,2],color="#b23b2a",ls="--",lw=.8,label="真实事件Z");common_layers(ax,layers,(layers[-1]["bottom_z_m"],layers[7]["top_z_m"]));ax.set(xlabel="单位高度计数密度 /（次/m）",title=date);ax.spines[["top","right"]].set_visible(False)
 axs[0].set_ylabel("Z坐标 / m");axs[0].legend(frameon=False);fig.suptitle("两个单事件煤层案例的Z向密度：T/S均守层，但层内形态不同");save(fig,"04_single_event_z_profiles")
def perturb_figure(rows):
 style();fig,axs=plt.subplots(2,2,figsize=(15.8/2.54,12/2.54),sharex=True,layout="constrained")
 for ax,(date,src) in zip(axs.flat,TARGETS):
  q=[r for r in rows if r["date"]==date and r["source_row"]==src]
  for m,c in zip(METHODS,("#777","#2f8bba","#d65f36")):ax.plot([r["delta_z_m"] for r in q],[r[f"{m}_normalized_TV"] for r in q],marker="o",ms=2.5,lw=.8,color=c,label=m)
  for r in q:
   if r["crossed_layer"]:ax.axvline(r["delta_z_m"],color="#b23b2a",lw=.6,alpha=.55)
  ax.set(title=f"{date} / source_row={src}",ylabel="相对未扰动场的归一化TV");ax.grid(lw=.3,alpha=.25)
 for ax in axs[1]:ax.set_xlabel("ΔZ / m（虚拟敏感性情景）")
 axs[0,0].legend(frameon=False);fig.suptitle("四条边界附近事件的扰动响应；红竖线表示该扰动发生跨层");save(fig,"05_boundary_perturbation_response")
def main():
 t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);data=build_data();layers=load_layers();ze=np.unique(np.round(np.r_[data.z_edges,[x["top_z_m"] for x in layers],[x["bottom_z_m"] for x in layers]],8));zc=(ze[:-1]+ze[1:])/2;lid=np.array([assign_layer(z,layers) for z in zc]);Tmat,_=vertical_transition(ze,lid,hz=10,beta=1);byday={str(d):data.events[i] for i,d in enumerate(data.days)}
 allC=[e for d in DATES for e in byday[d] if e[0]==2];xy={e[5]:(gaussian_bin_mass(data.x_edges,[e[6]],80)[0],gaussian_bin_mass(data.y_edges,[e[7]],80)[0]) for e in allC};print("[1/4] 冻结31条C事件、一次Z转移矩阵和XY核",flush=True)
 shape=[];diff=[];original={};cache={"x_edges":data.x_edges,"y_edges":data.y_edges,"z_edges":ze}
 existing=np.load(DAILY/"daily_projection_cache.npz");reuse_err=0
 for date in DATES:
  ev=[e for e in byday[date] if e[0]==2];f,xyz,el,iz=build(ev,data.x_edges,data.y_edges,ze,lid,Tmat,layers,xy);original[date]=(f,xyz,el,iz,ev);shape+=metrics(date,f,xyz,el,iz,ze,lid,layers);diff+=differences(date,f)
  reuse_err=max(reuse_err,float(np.max(abs(f["G"].sum(1)-existing[f"{date}_C_gaussian_XZ"]))),float(np.max(abs(f["S"].sum(1)-existing[f"{date}_C_final_XZ"]))))
  for m in METHODS:cache[f"{date}_{m}_XZ"]=f[m].sum(1);cache[f"{date}_{m}_YZ"]=f[m].sum(2);cache[f"{date}_{m}_Z"]=f[m].sum((1,2))
 write_csv(OUT/"original_layer_shape_metrics.csv",shape);write_csv(OUT/"original_method_field_differences.csv",diff);print(f"[2/4] 5个原始日期完成；既有G/S投影最大差{reuse_err:.3g}",flush=True)
 perturb=[];pl=[]
 for date,src in TARGETS:
  base=original[date];idx=next(i for i,e in enumerate(base[4]) if e[5]==src);old=base[4][idx];oldz=old[8];oldl=assign_layer(oldz,layers);oldcell=int(np.searchsorted(ze,oldz,side="right")-1)
  for dz0 in DELTAS:
   ev=list(base[4]);q=list(old);q[8]=oldz+dz0;ev[idx]=tuple(q);f,xyz,el,iz=build(ev,data.x_edges,data.y_edges,ze,lid,Tmat,layers,xy);newl=assign_layer(q[8],layers);newcell=int(np.searchsorted(ze,q[8],side="right")-1);row={"date":date,"source_row":src,"original_z_m":oldz,"new_z_m":q[8],"delta_z_m":dz0,"original_layer":f"L{layers[oldl]['layer']:02d}","new_layer":f"L{layers[newl]['layer']:02d}","original_z_cell":oldcell,"new_z_cell":newcell,"crossed_layer":newl!=oldl,"only_crossed_cell_boundary":newcell!=oldcell and newl==oldl}
   for m in METHODS:
    d=.5*np.abs(f[m]-base[0][m]).sum();row[f"{m}_half_L1_mass"]=d;row[f"{m}_normalized_TV"]=d/len(ev);row[f"{m}_mean_z_change_m"]=(f[m].sum((1,2))*zc).sum()/len(ev)-(base[0][m].sum((1,2))*zc).sum()/len(ev)
    a=np.array([f[m][lid==l].sum() for l in range(15)]);b=np.array([base[0][m][lid==l].sum() for l in range(15)])
    for li,L in enumerate(layers):pl.append({"date":date,"source_row":src,"delta_z_m":dz0,"method":m,"layer":f"L{L['layer']:02d}","mass_change":a[li]-b[li]})
   perturb.append(row)
 write_csv(OUT/"perturbation_cases.csv",perturb);write_csv(OUT/"perturbation_layer_changes.csv",pl);np.savez_compressed(OUT/"comparison_plot_cache.npz",**cache);print("[3/4] 24个扰动案例完成",flush=True)
 cloud("2021-03-20",original["2021-03-20"][0],original["2021-03-20"][1],layers,data.x_edges,data.y_edges,ze,"01_2021-03-20_GTS_coal");cloud("2021-03-25",original["2021-03-25"][0],original["2021-03-25"][1],layers,data.x_edges,data.y_edges,ze,"02_2021-03-25_GTS_neighbors");cloud("2023-07-05",original["2023-07-05"][0],original["2023-07-05"][1],layers,data.x_edges,data.y_edges,ze,"03_2023-07-05_GTS_active",True);curve_figure(original,ze,layers);perturb_figure(perturb)
 # 汇总与有限核验。
 cross=[r for r in perturb if r["crossed_layer"]];summary=[]
 for typ,q in (("same_layer",[r for r in perturb if not r["crossed_layer"]]),("cross_layer",cross)):
  for m in METHODS:summary.append({"case_type":typ,"method":m,"n":len(q),"mean_normalized_TV":np.mean([r[f"{m}_normalized_TV"] for r in q]) if q else "NA","max_normalized_TV":max([r[f"{m}_normalized_TV"] for r in q],default="NA")})
 write_csv(OUT/"perturbation_summary.csv",summary);checks={"dates":list(DATES),"C_events":len(allC),"perturbations":len(perturb),"cross_layer_cases":len(cross),"existing_GS_projection_max_abs_error":reuse_err,"T_min":min(original[d][0]["T"].min() for d in DATES),"max_method_total_error":max(abs(original[d][0][m].sum()-len(original[d][4])) for d in DATES for m in METHODS),"max_T_layer_error":max(abs(original[d][0]["T"][lid==l].sum()-np.sum(original[d][2]==l)) for d in DATES for l in range(15)),"max_T_XY_error":max(np.max(abs(original[d][0]["T"].sum(0)-original[d][0]["G"].sum(0))) for d in DATES)}
 assert checks["perturbations"]==24 and checks["existing_GS_projection_max_abs_error"]<1e-12 and max(checks["max_method_total_error"],checks["max_T_layer_error"],checks["max_T_XY_error"])<1e-10 and checks["T_min"]>=0;(OUT/"numeric_check.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf8")
 # 基于诊断而非预设胜负给出有限推荐。
 tv={m:np.mean([float(r["TV_uniform"]) for r in shape if r["method"]==m and r["TV_uniform"]!="NA"]) for m in METHODS};same={r["method"]:r["mean_normalized_TV"] for r in summary if r["case_type"]=="same_layer"};crossm={r["method"]:r["mean_normalized_TV"] for r in summary if r["case_type"]=="cross_layer"}
 report=f'''# 单日G/T/S与层界敏感性比较

G为普通高斯；T为每条事件按规范所属层截断Z高斯并逐事件归一；S为β=1层界扩散后逐层逐XY列守恒。XY=80 m、Z=10 m固定。只用冻结5日31条C事件；24个ΔZ为虚拟敏感性情景，不是实测定位误差。

## 回答
1. **S相对T增加的作用**：两者都精确保留层计数及层内XY边缘；S先通过有限体积层界扩散形成参考，再投影，因此其层内Z形态受扩散和界面阻力共同影响，而T仅保留截断高斯形态。G/T、G/S及T/S的实际场差见`original_method_field_differences.csv`。
2. **层内高度信息**：有事件层平均`TV_uniform`为G={tv['G']:.4f}、T={tv['T']:.4f}、S={tv['S']:.4f}；越小只代表越均匀，不等于更好。原始Z及落格中心偏移见逐层表。就保留事件中心附近形态而言，T定义更直接；S没有在这5天自动证明更优。
3. **边界敏感性**：同层扰动平均归一化TV为G/T/S={same['G']:.4g}/{same['T']:.4g}/{same['S']:.4g}；跨层为{crossm['G']:.4g}/{crossm['T']:.4g}/{crossm['S']:.4g}。G连续响应；T/S跨层时因归属和守恒目标改变出现定义性跳变，这不是数值错误。
4. **有限推荐**：推荐T先进入后续有限标签对照，原因是定义更简单、逐事件可解释、严格守层且更直接保留事件高度中心；S保留为复杂对照，用于检验其扩散参考是否带来可观察优势。本推荐只适用于当前参数和5日案例，不证明物理真实性或预测提升。

单事件案例中T不会被强制铺成均匀煤层；S是否更均匀由`TV_uniform`实测。L19厚0.61 m，任何少量质量换算为密度都可能形成深条带。守恒是构造性质；零事件层归零不能推导未来无事件。170孔水平层序、Z基准、定位精度和监测完整性仍待核实。
''';(OUT/"README_中文.md").write_text(report,encoding="utf8");(OUT/"method_definition.json").write_text(json.dumps({"G":"finite-domain normalized 80m XY x 10m Z Gaussian bin mass","T":"per-event Z Gaussian truncated to canonical source layer then per-event normalized; same XY","S":"beta=1 finite-volume boundary diffusion then layer-by-XY-column KL projection","deltas_m":DELTAS},ensure_ascii=False,indent=2),encoding="utf8");(OUT/"captions_中文.md").write_text("图1—3：三个单日案例G/T/S的XZ、YZ积分投影；同日同投影共用色标。\n图4：两个单事件煤层案例的单位高度计数密度。\n图5：24个虚拟Z扰动相对各自未扰动场的归一化TV；红线为跨层点。\n",encoding="utf8")
 files=sorted(x for x in OUT.rglob("*") if x.is_file() and x.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("".join(f"{sha(x)}  {x.relative_to(OUT).as_posix()}\n" for x in files),encoding="utf8");print(f"[4/4] 5组图、报告和核验完成；{time.perf_counter()-t:.1f}s",flush=True)
if __name__=="__main__":main()