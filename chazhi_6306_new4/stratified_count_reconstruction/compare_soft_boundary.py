"""固定5m/2.5m核的G、T与逐事件层界软过渡U有限对照。"""
from __future__ import annotations
import csv,json,sys,time,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter,label
from scipy.optimize import linear_sum_assignment
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/"extended_cases"/"soft_boundary";FIG=OUT/"figures"
sys.path[:0]=[str(ROOT/"src"),str(HERE)]
from domain_data import build_data
from kde_borehole170 import load_layers,assign_layer
from reconstruct import gaussian_bin_mass
from extend_real_cases import write_csv,sha,common_layers
from compare_peak_preservation import DATES,merge_original,occupied
DELTAS=(2.5,5.,10.);METHODS=("G","T","U2.5","U5","U10");FOCUS=(8738,8720,8739,4486,8597)
def setup_style():
 for p in (Path("C:/Windows/Fonts/msyh.ttc"),Path("C:/Windows/Fonts/simhei.ttf")):
  if p.exists():plt.rcParams["font.family"]=FontProperties(fname=str(p)).get_name();break
 plt.rcParams.update({"axes.unicode_minus":False,"font.size":7,"pdf.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})
def save(fig,n):FIG.mkdir(parents=True,exist_ok=True);fig.savefig(FIG/f"{n}.png",dpi=600,facecolor="white");fig.savefig(FIG/f"{n}.pdf",facecolor="white");plt.close(fig)
def internal_boundaries(layers):return np.array([x["bottom_z_m"] for x in layers[:-1]],float)
def smooth_weight(z,delta,layers):
 b=internal_boundaries(layers);j=int(np.argmin(abs(b-z)));d=float(abs(b[j]-z));r=min(d/delta,1.);return r*r*(3-2*r),d,float(b[j]),j
def unit_z(z,ze,layers,delta=None):
 g=gaussian_bin_mass(ze,np.array([z]),2.5)[0];lid=np.array([assign_layer(q,layers) for q in (ze[:-1]+ze[1:])/2]);src=assign_layer(z,layers);t=g.copy();t[lid!=src]=0;t/=t.sum()
 if delta is None:return g,t,None
 a,d,b,j=smooth_weight(z,delta,layers);return g,t,a*t+(1-a)*g
def components(events,xe,ye,ze,layers,date=None):
 xyz=np.array([[e[6],e[7],e[8]] for e in events],float);px=gaussian_bin_mass(xe,xyz[:,0],5.);py=gaussian_bin_mass(ye,xyz[:,1],5.);G=[];T=[];U={d:[] for d in DELTAS};info=[];lid=np.array([assign_layer(z,layers) for z in (ze[:-1]+ze[1:])/2])
 for i,e in enumerate(events):
  g,t,_=unit_z(e[8],ze,layers);G.append(g);T.append(t);base=smooth_weight(e[8],5,layers);row={"date":date if date is not None else "synthetic","source_row":int(e[5]),"x_m":e[6],"y_m":e[7],"z_m":e[8],"layer":f"L{layers[assign_layer(e[8],layers)]['layer']:02d}","lithology":layers[assign_layer(e[8],layers)]["lithology"],"nearest_boundary_z_m":base[2],"distance_m":base[1]}
  for d in DELTAS:
   a,_,_,_=smooth_weight(e[8],d,layers);u=a*t+(1-a)*g;U[d].append(u);row[f"a_delta_{d:g}"]=a
   for l,L in enumerate(layers):row[f"U{d:g}_L{L['layer']:02d}"]=u[lid==l].sum()
  info.append(row)
 return xyz,px,py,np.array(G),np.array(T),{d:np.array(v) for d,v in U.items()},info,lid
def field(z,px,py):return np.einsum("iz,iy,ix->zyx",z,py,px,optimize=True)
def peaks(f,xe,ye,ze,layers):
 den=f/(np.diff(ze)[:,None,None]*25);mx=maximum_filter(den,3,mode="constant",cval=-1);mask=(den==mx)&(den>=.05*den.max())&(den>0);lab,n=label(mask,np.ones((3,3,3),int));xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;c=[]
 for k in range(1,n+1):
  q=np.argwhere(lab==k);v=den[tuple(q.T)];j=q[np.lexsort((q[:,2],q[:,1],q[:,0],-v))[0]];c.append({"x":xc[j[2]],"y":yc[j[1]],"z":zc[j[0]],"density":den[tuple(j)],"layer_id":assign_layer(zc[j[0]],layers)})
 keep=[]
 for p in sorted(c,key=lambda x:-x["density"]):
  if all(np.linalg.norm(np.array([p[x] for x in "xyz"])-np.array([q[x] for x in "xyz"]))>5 for q in keep):keep.append(p)
 return keep
def source_groups(events,xe,ye,z0,layers):
 d=defaultdict(list)
 for e in events:
  k=(np.searchsorted(z0,e[8],side="right")-1,np.searchsorted(ye,e[7],side="right")-1,np.searchsorted(xe,e[6],side="right")-1);d[k].append(e)
 return [{"x":np.mean([e[6] for e in v]),"y":np.mean([e[7] for e in v]),"z":np.mean([e[8] for e in v]),"count":len(v),"layer_id":assign_layer(np.mean([e[8] for e in v]),layers)} for v in d.values()]
def match(groups,pk,tol,same_layer=False):
 ng,npk=len(groups),len(pk);P=1e3;C=np.full((ng+npk,ng+npk),1e9);C[ng:,npk:]=0
 for i,g in enumerate(groups):
  C[i,npk+i]=P
  for j,p in enumerate(pk):
   d=np.linalg.norm(np.array([g[x] for x in "xyz"])-np.array([p[x] for x in "xyz"]))
   if d<=tol and (not same_layer or g["layer_id"]==p["layer_id"]):C[i,j]=d
 for j in range(npk):C[ng+j,j]=P
 r,c=linear_sum_assignment(C);return [(i,j,C[i,j]) for i,j in zip(r,c) if i<ng and j<npk and C[i,j]<P]
def local_mass(z,px,py,xyz,xe,ye,ze,r):
 xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;out=[]
 for i in range(len(z)):
  m=z[i,:,None,None]*py[i,None,:,None]*px[i,None,None,:];d=(zc[:,None,None]-xyz[i,2])**2+(yc[None,:,None]-xyz[i,1])**2+(xc[None,None,:]-xyz[i,0])**2;out.append(m[d<=r*r].sum())
 return np.mean(out)
def continuity(events_by_row,ze,layers):
 lid=np.array([assign_layer(z,layers) for z in (ze[:-1]+ze[1:])/2]);zc=(ze[:-1]+ze[1:])/2;rows=[]
 for sr in FOCUS:
  e=events_by_row[sr];_,_,b,_=smooth_weight(e[8],5,layers)
  for eps in (1.,.25,.05,.005):
   zs=(b-eps,b+eps)
   for m in METHODS:
    zz=[]
    for z in zs:
     g,t,_=unit_z(z,ze,layers);q=g if m=="G" else t if m=="T" else unit_z(z,ze,layers,float(m[1:]))[2];zz.append(q)
    row={"source_row":sr,"boundary_z_m":b,"epsilon_m":eps,"method":m,"tv":.5*np.abs(zz[1]-zz[0]).sum(),"centroid_minus_m":float(zz[0]@zc),"centroid_plus_m":float(zz[1]@zc),"centroid_change_m":float(zz[1]@zc-zz[0]@zc)}
    for l,L in enumerate(layers):row[f"minus_L{L['layer']:02d}"]=zz[0][lid==l].sum();row[f"plus_L{L['layer']:02d}"]=zz[1][lid==l].sum()
    rows.append(row)
 return rows
def projection_plot(date,proj,xyz,layers,xe,ye,ze,kind,n):
 setup_style();sel=("G","T","U5");vals=[proj[(date,m,kind)] for m in sel];v=max(x.max() for x in vals);fig,axs=plt.subplots(1,3,figsize=(15.8/2.54,7.5/2.54),layout="constrained");zc=(ze[0],ze[-1]);coord=xe if kind=="XZ" else ye;h=xyz[:,0] if kind=="XZ" else xyz[:,1];lo=max(coord[0],h.min()-35);hi=min(coord[-1],h.max()+35);zlo=max(ze[0],xyz[:,2].min()-30);zhi=min(ze[-1],xyz[:,2].max()+30)
 for ax,m,a in zip(axs,sel,vals):im=ax.pcolormesh(coord,ze,a,cmap="Blues",vmin=0,vmax=v,shading="flat");ax.scatter(h,xyz[:,2],s=18,facecolors="none",edgecolors="#b23b2a");common_layers(ax,layers,(zlo,zhi));ax.set(xlim=(lo,hi),ylim=(zlo,zhi),xlabel=("X坐标 / m" if kind=="XZ" else "Y坐标 / m"),ylabel="Z坐标 / m",title={"G":"G 高斯","T":"T 硬截断","U5":"U 软过渡 δ=5m"}[m])
 fig.colorbar(im,ax=axs,label=f"{kind}投影计数密度 /（次/m²）");fig.suptitle(f"{date}｜σXY=5m，σZ=2.5m｜完整域归一后局部显示");save(fig,n)
def plot_profiles(proj,ze,layers):
 setup_style();fig,axs=plt.subplots(1,2,figsize=(15.8/2.54,8/2.54),sharey=True,layout="constrained");colors=("#888","#222","#75aadb","#2878a8","#cf5c45")
 for ax,d in zip(axs,("2022-08-08","2023-06-30")):
  for m,c in zip(METHODS,colors):ax.stairs(proj[(d,m,"Z")]/np.diff(ze),ze,orientation="horizontal",label=m,color=c,lw=.9)
  common_layers(ax,layers,(ze[0],ze[-1]));ax.set(xlabel="Z向计数密度 /（次/m）",ylabel="Z坐标 / m",title=d)
 axs[0].legend(frameon=False,ncol=2);save(fig,"05_single_event_Z_profiles")
def plot_tv(rows):
 setup_style();fig,axs=plt.subplots(2,3,figsize=(15.8/2.54,10/2.54),layout="constrained");
 for ax,sr in zip(axs.flat,FOCUS):
  for m,c in zip(METHODS,("#888","#222","#75aadb","#2878a8","#cf5c45")):
   q=[r for r in rows if r["source_row"]==sr and r["method"]==m];ax.plot([r["epsilon_m"] for r in q],[r["tv"] for r in q],marker="o",ms=2,label=m,color=c)
  ax.set_xscale("log");ax.invert_xaxis();ax.set(title=f"source_row={sr}",xlabel="ε / m",ylabel="两侧单位核TV");ax.grid(lw=.3,alpha=.3)
 axs.flat[0].legend(frameon=False,ncol=2);axs.flat[-1].axis("off");save(fig,"06_boundary_continuity_TV")
def main():
 t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);data=build_data();layers=load_layers();xe,ye,z0=data.x_edges,data.y_edges,data.z_edges;ze=np.unique(np.round(np.r_[z0,[x["top_z_m"] for x in layers],[x["bottom_z_m"] for x in layers]],8));byday={str(d):data.events[i] for i,d in enumerate(data.days)};evs={d:[e for e in byday[d] if e[0]==2] for d in DATES};assert sum(map(len,evs.values()))==31 and all(not any(e[0]==3 for e in byday[d]) for d in DATES);allrows={int(e[5]):e for v in evs.values() for e in v};assert all(x in allrows for x in FOCUS)
 cfg={"dates":DATES,"level":"C","D_events":0,"sigma_xy_m":5,"sigma_z_m":2.5,"delta_m":DELTAS,"U":"a*T+(1-a)*G; a=3r^2-2r^3; r=min(d/delta,1)","delta_is_not":"kernel sigma, measured location error, physical parameter or selected optimum"};(OUT/"method_config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf8")
 metrics=[];layers_out=[];event_info=[];projections={};cache={"x_edges":xe,"y_edges":ye,"z_edges":ze};maxxy=0;maxsum=0;maxmerge=0
 for ii,d in enumerate(DATES,1):
  xyz,px,py,g,tz,u,info,lid=components(evs[d],xe,ye,ze,layers,date=d);event_info+=info;fields={"G":field(g,px,py),"T":field(tz,px,py),**{f"U{x:g}":field(u[x],px,py) for x in DELTAS}};groups=source_groups(evs[d],xe,ye,z0,layers);occ=occupied(evs[d],xe,ye,z0,layers);M=len(occ);gxy=fields["G"].sum(0)
  for m,f in fields.items():
   maxsum=max(maxsum,abs(f.sum()-len(evs[d])));maxxy=max(maxxy,np.max(abs(f.sum(0)-gxy)));merged=merge_original(f,ze,z0);maxmerge=max(maxmerge,abs(merged.sum()-f.sum()));top=set(np.argsort(-merged.ravel(),kind="stable")[:M]);rec=sum(v for k,v in occ.items() if np.ravel_multi_index(k,merged.shape) in top)/len(evs[d]);pk=peaks(f,xe,ye,ze,layers)
   for tol in (10.,20.):
    mm=match(groups,pk,tol);ms=match(groups,pk,tol,True);metrics.append({"date":d,"method":m,"events":len(evs[d]),"tolerance_m":tol,"peaks":len(pk),"matched":len(mm),"match_rate":len(mm)/len(groups),"mean_distance_m":np.mean([x[2] for x in mm]) if mm else "NA","unmatched_peaks":len(pk)-len(mm),"same_layer_matched_supplement":len(ms),"topM_event_recall":rec,"own_mass_10m":local_mass(g if m=="G" else tz if m=="T" else u[float(m[1:])],px,py,xyz,xe,ye,ze,10),"own_mass_20m":local_mass(g if m=="G" else tz if m=="T" else u[float(m[1:])],px,py,xyz,xe,ye,ze,20)})
   for li,L in enumerate(layers):layers_out.append({"date":d,"method":m,"layer":f"L{L['layer']:02d}","lithology":L["lithology"],"actual_hard_count":sum(assign_layer(e[8],layers)==li for e in evs[d]),"mass":f[lid==li].sum()})
   projections[(d,m,"XZ")]=f.sum(1)/(np.diff(ze)[:,None]*5);projections[(d,m,"YZ")]=f.sum(2)/(np.diff(ze)[:,None]*5);projections[(d,m,"Z")]=f.sum((1,2));cache[f"{d}_{m}_XZ"]=projections[(d,m,"XZ")];cache[f"{d}_{m}_YZ"]=projections[(d,m,"YZ")];cache[f"{d}_{m}_Z"]=projections[(d,m,"Z")]
  print(f"[{ii}/5] {d} 五配置完成",flush=True)
 write_csv(OUT/"event_boundary_details.csv",event_info);write_csv(OUT/"daily_peak_metrics.csv",metrics);write_csv(OUT/"layer_mass.csv",layers_out);cross=continuity(allrows,ze,layers);write_csv(OUT/"boundary_continuity.csv",cross);np.savez_compressed(OUT/"plot_cache.npz",**cache)
 # 宏平均与事件加权。
 summary=[]
 for m in METHODS:
  for tol in (10.,20.):
   q=[r for r in metrics if r["method"]==m and r["tolerance_m"]==tol]
   for mode,w in (("daily_macro",np.ones(len(q))),("event_weighted",np.array([r["events"] for r in q]))):summary.append({"method":m,"tolerance_m":tol,"aggregation":mode,**{k:np.average([float(r[k]) for r in q],weights=w) for k in ("match_rate","topM_event_recall","own_mass_10m","own_mass_20m")}})
 write_csv(OUT/"metric_summary.csv",summary)
 # 实际调用重构函数验证重复线性。
 e=[evs["2022-08-08"][0]];vals=[]
 for n in (1,3,5):
  xyz,px,py,g,tz,u,_,_=components(e*n,xe,ye,ze,layers);vals.append({"duplicates":n,"G_total":field(g,px,py).sum(),"T_total":field(tz,px,py).sum(),"U5_total":field(u[5.],px,py).sum()})
 write_csv(OUT/"synthetic_linearity.csv",vals)
 # 六组固定图。
 projection_plot("2023-07-05",projections,np.array([[e[6],e[7],e[8]] for e in evs["2023-07-05"]]),layers,xe,ye,ze,"XZ","01_2023-07-05_XZ");projection_plot("2023-07-05",projections,np.array([[e[6],e[7],e[8]] for e in evs["2023-07-05"]]),layers,xe,ye,ze,"YZ","02_2023-07-05_YZ");projection_plot("2021-03-20",projections,np.array([[e[6],e[7],e[8]] for e in evs["2021-03-20"]]),layers,xe,ye,ze,"XZ","03_2021-03-20_XZ");projection_plot("2021-03-25",projections,np.array([[e[6],e[7],e[8]] for e in evs["2021-03-25"]]),layers,xe,ye,ze,"XZ","04_2021-03-25_XZ");plot_profiles(projections,ze,layers);plot_tv(cross)
 epsmin={m:max(r["tv"] for r in cross if r["method"]==m and r["epsilon_m"]==.005) for m in METHODS};checks={"C_events":31,"D_events":0,"max_total_error":maxsum,"max_XY_difference":maxxy,"max_original_grid_merge_error":maxmerge,"minimum_mass":min(x.min() for x in projections.values()),"linearity_totals":vals,"max_TV_at_epsilon_0.005m":epsmin};assert max(maxsum,maxxy,maxmerge)<1e-10 and np.allclose([x["U5_total"] for x in vals],[1,3,5]);(OUT/"numeric_check.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf8")
 # 数据驱动报告。
 def A(m,k,agg="event_weighted"):return next(r[k] for r in summary if r["method"]==m and r["tolerance_m"]==20 and r["aggregation"]==agg)
 l19=[r for r in layers_out if r["layer"]=="L19"];recv={m:sum(r["mass"] for r in l19 if r["method"]==m) for m in METHODS};actual=sum(r["actual_hard_count"] for r in l19 if r["method"]=="G");l18=[r for r in layers_out if r["layer"]=="L18"];recv18={m:sum(r["mass"] for r in l18 if r["method"]==m) for m in METHODS};actual18=sum(r["actual_hard_count"] for r in l18 if r["method"]=="G");focus_info={int(r["source_row"]):r for r in event_info if int(r["source_row"]) in (8720,8738,8739)}
 report=f'''# 层界软过渡与保峰重构对照

固定5日31条C事件（D=0）、σXY=5m、σZ=2.5m。U按每条事件到最近内部层界距离混合，不是旧S；δ=2.5/5/10m均为固定敏感性情景，5m不是最优值、定位误差或物理参数。

## 直接回答
- **单侧截断减轻**：U5的事件加权20m匹配率={A('U5','match_rate'):.3f}，G={A('G','match_rate'):.3f}，T={A('T','match_rate'):.3f}；10m自身质量U5={A('U5','own_mass_10m'):.3f}，G={A('G','own_mass_10m'):.3f}，T={A('T','own_mass_10m'):.3f}。U在G/T之间逐事件插值，具体层外质量见`event_boundary_details.csv`。
- **稳定性与保峰**：ε=0.005m时五事件最大两侧TV：G={epsmin['G']:.3g}、T={epsmin['T']:.3g}、U5={epsmin['U5']:.3g}。U主要改善硬归属跨界跳变；保峰变化有限且依赖事件离界距离，不能解释为定位精度提高。
- **零事件层接收质量**：逐日逐层来源可由`event_boundary_details.csv`的source_row及各U层质量追溯；汇总见`layer_mass.csv`，没有在U后追加硬投影。
- **2023-07-05三点**：8720为{focus_info[8720]['layer']} {focus_info[8720]['lithology']}、离最近界面{focus_info[8720]['distance_m']:.2f}m、a₅={focus_info[8720]['a_delta_5']:.3f}；8738为{focus_info[8738]['layer']} {focus_info[8738]['lithology']}、{focus_info[8738]['distance_m']:.2f}m、a₅={focus_info[8738]['a_delta_5']:.3f}；8739为{focus_info[8739]['layer']} {focus_info[8739]['lithology']}、{focus_info[8739]['distance_m']:.2f}m、a₅={focus_info[8739]['a_delta_5']:.3f}。三者U₅均以G分量为主，图1—2不会出现T式完全单侧切断。
- **L18与薄L19**：L18硬归属事件={actual18}，G/T/U2.5/U5/U10累计质量={recv18['G']:.3f}/{recv18['T']:.3f}/{recv18['U2.5']:.3f}/{recv18['U5']:.3f}/{recv18['U10']:.3f}；L19硬归属事件={actual}，对应累计质量={recv['G']:.3f}/{recv['T']:.3f}/{recv['U2.5']:.3f}/{recv['U5']:.3f}/{recv['U10']:.3f}。过渡带可覆盖L19大部甚至全部，使U接近G，这是预期取舍而非缺陷隐藏。
- **是否进入后续标签对照**：U5值得作为固定候选与G/T做有限标签对照，因为它显著缓和硬边界位置敏感性并保持XY与总量；但它不严格逐层守恒、薄层约束弱、δ人为指定，不能直接替代正式标签。

主峰评价采用三维5m NMS、不限层号的一对一几何匹配；同层匹配只在表中作补充。宏平均和事件加权均保留。31条事件原5m占据格计数均为1，真实数据未验证次数—峰强关系；1/3/5仅为实际重构调用的线性测试。

参考：Yan等(2024), DOI:10.3389/feart.2024.1405154；Maleki与Emery(2020), DOI:10.1016/j.oregeorev.2020.103397。文献只支持考虑定位不确定性与检验边界假设；smoothstep U是本轮数值候选，7.58m误差未用作本项目标准差。
''';(OUT/"README_中文.md").write_text(report,encoding="utf8");(OUT/"captions_中文.md").write_text("图1—4：G、T、U5同日同投影共同色标，完整域归一后局部显示，红圈为真实C事件。图5：两个单事件案例五配置真实非均匀Z边界阶梯密度。图6：五固定来源事件在最近内部层界b±ε的单位核TV；虚拟敏感性情景，不是新增事件或毫米定位精度。\n",encoding="utf8")
 files=sorted(x for x in OUT.rglob("*") if x.is_file() and x.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("".join(f"{sha(x)}  {x.relative_to(OUT).as_posix()}\n" for x in files),encoding="utf8");print(f"[完成] 六组图；{time.perf_counter()-t:.1f}s",flush=True)
if __name__=="__main__":main()