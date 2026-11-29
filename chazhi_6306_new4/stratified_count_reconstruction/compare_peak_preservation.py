"""5个冻结单日案例的G/T固定带宽保峰对照（CPU float64）。"""
from __future__ import annotations
import csv,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter,label
from scipy.optimize import linear_sum_assignment
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/"extended_cases"/"peak_preservation";FIG=OUT/"figures"
sys.path[:0]=[str(ROOT/"src"),str(HERE)]
from domain_data import build_data
from kde_borehole170 import load_layers,assign_layer
from reconstruct import gaussian_bin_mass
from extend_real_cases import write_csv,sha,common_layers
DATES=("2021-03-20","2021-03-25","2022-08-08","2023-06-30","2023-07-05")
SCALES=(("wide",80.,10.),("local1",20.,5.),("local2",10.,2.5),("local3",5.,2.5));METHODS=("G","T")
def style():
 for p in (Path("C:/Windows/Fonts/msyh.ttc"),Path("C:/Windows/Fonts/simhei.ttf")):
  if p.exists():plt.rcParams["font.family"]=FontProperties(fname=str(p)).get_name();break
 plt.rcParams.update({"axes.unicode_minus":False,"font.size":7.1,"axes.titlesize":8,"axes.labelsize":7.7,"xtick.labelsize":6.5,"ytick.labelsize":6.5,"legend.fontsize":6.5,"pdf.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})
def save(fig,name):FIG.mkdir(parents=True,exist_ok=True);fig.savefig(FIG/f"{name}.png",dpi=600,facecolor="white");fig.savefig(FIG/f"{name}.pdf",facecolor="white");plt.close(fig)
def axes(events,xe,ye,ze,hxy,hz,layers):
 xyz=np.asarray([[e[6],e[7],e[8]] for e in events]);px=gaussian_bin_mass(xe,xyz[:,0],hxy);py=gaussian_bin_mass(ye,xyz[:,1],hxy);pz=gaussian_bin_mass(ze,xyz[:,2],hz);el=np.array([assign_layer(z,layers) for z in xyz[:,2]]);zc=(ze[:-1]+ze[1:])/2;lid=np.array([assign_layer(z,layers) for z in zc]);return xyz,px,py,pz,el,lid
def fields(events,xe,ye,ze,hxy,hz,layers):
 xyz,px,py,pz,el,lid=axes(events,xe,ye,ze,hxy,hz,layers);G=np.einsum("iz,iy,ix->zyx",pz,py,px,optimize=True);pt=pz.copy()
 for i,l in enumerate(el):pt[i,lid!=l]=0;pt[i]/=pt[i].sum()
 T=np.einsum("iz,iy,ix->zyx",pt,py,px,optimize=True);return {"G":G,"T":T},(xyz,px,py,pz,pt,el,lid)
def merge_original(field,ze,z0):
 k=np.minimum(np.searchsorted(z0,(ze[:-1]+ze[1:])/2,side="right")-1,len(z0)-2);out=np.zeros((len(z0)-1,*field.shape[1:]))
 for i,j in enumerate(k):out[j]+=field[i]
 return out
def occupied(events,xe,ye,z0,layers):
 d=defaultdict(int)
 for e in events:
  ix=min(np.searchsorted(xe,e[6],side="right")-1,len(xe)-2);iy=min(np.searchsorted(ye,e[7],side="right")-1,len(ye)-2);iz=min(np.searchsorted(z0,e[8],side="right")-1,len(z0)-2);d[(iz,iy,ix)]+=1
 return d
def local_retention(date,events,method,scale,parts,xe,ye,ze):
 xyz,px,py,pz,pt,el,lid=parts;xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;rows=[]
 for i,e in enumerate(events):
  z=pt[i] if method=="T" else pz[i];dx=(xc[None,None,:]-xyz[i,0])**2;dy=(yc[None,:,None]-xyz[i,1])**2;dz=(zc[:,None,None]-xyz[i,2])**2
  w=z[:,None,None]*py[i][None,:,None]*px[i][None,None,:]
  rows.append({"date":date,"source_row":e[5],"method":method,"scale":scale,"hxy_m":next(x[1] for x in SCALES if x[0]==scale),"hz_m":next(x[2] for x in SCALES if x[0]==scale),"mass_within_10m":w[(dx+dy+dz)<=100].sum(),"mass_within_20m":w[(dx+dy+dz)<=400].sum(),"definition":"cell center Euclidean distance; own kernel only"})
 return rows
def detect_peaks(field,xe,ye,ze,layers,frac):
 vol=np.diff(ze)[:,None,None]*np.diff(ye)[None,:,None]*np.diff(xe)[None,None,:];den=field/vol;mx=maximum_filter(den,size=3,mode="constant",cval=-np.inf);mask=(den==mx)&(den>=frac*den.max())&(den>0);lab,n=label(mask,structure=np.ones((3,3,3),int));xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;c=[]
 for k in range(1,n+1):
  idx=np.argwhere(lab==k);v=den[tuple(idx.T)];j=idx[np.lexsort((idx[:,2],idx[:,1],idx[:,0],-v))[0]];c.append({"iz":int(j[0]),"iy":int(j[1]),"ix":int(j[2]),"x":xc[j[2]],"y":yc[j[1]],"z":zc[j[0]],"density":den[tuple(j)],"layer_id":assign_layer(zc[j[0]],layers),"platform_cells":len(idx)})
 # 同层5m NMS；密度降序、索引升序固定平局。
 keep=[]
 for q in sorted(c,key=lambda r:(-r["density"],r["iz"],r["iy"],r["ix"])):
  if all(q["layer_id"]!=r["layer_id"] or np.linalg.norm(np.array([q["x"],q["y"],q["z"]])-np.array([r["x"],r["y"],r["z"]]))>5 for r in keep):keep.append(q)
 return keep
def source_groups(events,xe,ye,z0,layers):
 d=defaultdict(list)
 for e in events:
  ix=min(np.searchsorted(xe,e[6],side="right")-1,len(xe)-2);iy=min(np.searchsorted(ye,e[7],side="right")-1,len(ye)-2);iz=min(np.searchsorted(z0,e[8],side="right")-1,len(z0)-2);d[(iz,iy,ix,assign_layer(e[8],layers))].append(e)
 return [{"group_id":i,"layer_id":k[3],"count":len(v),"x":np.mean([e[6] for e in v]),"y":np.mean([e[7] for e in v]),"z":np.mean([e[8] for e in v]),"source_rows":";".join(str(e[5]) for e in v)} for i,(k,v) in enumerate(sorted(d.items()))]
def match_peaks(groups,peaks,tol):
 ng,npk=len(groups),len(peaks);P=1000.;N=ng+npk;C=np.full((N,N),1e9);C[ng:,npk:]=0
 for i,g in enumerate(groups):
  C[i,npk+i]=P
  for j,p in enumerate(peaks):
   d=np.linalg.norm(np.array([g["x"],g["y"],g["z"]])-np.array([p["x"],p["y"],p["z"]]))
   if g["layer_id"]==p["layer_id"] and d<=tol:C[i,j]=d
 for j in range(npk):C[ng+j,j]=P
 rr,cc=linear_sum_assignment(C);return [(i,j,C[i,j]) for i,j in zip(rr,cc) if i<ng and j<npk and C[i,j]<P]
def evaluate(date,events,method,scale,field,parts,xe,ye,ze,z0,layers):
 occ=occupied(events,xe,ye,z0,layers);merged=merge_original(field,ze,z0);M=len(occ);order=np.argsort(-merged.ravel(),kind="stable")[:M];top=set(map(int,order));found=sum(np.ravel_multi_index(k,merged.shape) in top for k in occ);count_found=sum(v for k,v in occ.items() if np.ravel_multi_index(k,merged.shape) in top);actual=np.bincount(parts[5],minlength=15);mass=np.array([field[parts[6]==l].sum() for l in range(15)]);vol=np.diff(ze)[:,None,None]*25;maxden=(field/vol).max();groups=source_groups(events,xe,ye,z0,layers);rows=[];peakrows=[];matchrows=[]
 for frac in (.01,.05):
  peaks=detect_peaks(field,xe,ye,ze,layers,frac)
  for j,p in enumerate(peaks):peakrows.append({"date":date,"method":method,"scale":scale,"threshold_fraction":frac,"peak_id":j,**p})
  for tol in (10.,20.):
   mm=match_peaks(groups,peaks,tol)
   for i,j,d in mm:matchrows.append({"date":date,"method":method,"scale":scale,"threshold_fraction":frac,"tolerance_m":tol,"group_id":groups[i]["group_id"],"group_count":groups[i]["count"],"peak_id":j,"distance_m":d,"peak_density_per_m3":peaks[j]["density"]})
   rows.append({"date":date,"method":method,"scale":scale,"threshold_fraction":frac,"tolerance_m":tol,"events":len(events),"source_groups":len(groups),"detected_peaks":len(peaks),"matched_groups":len(mm),"match_rate":len(mm)/len(groups),"mean_match_distance_m":np.mean([x[2] for x in mm]) if mm else "NA","unmatched_peaks":len(peaks)-len(mm),"unmatched_groups":len(groups)-len(mm),"occupied_original_cells":M,"topM_cell_recall":found/M,"topM_event_count_recall":count_found/len(events),"max_density_per_m3":maxden,"total_error":field.sum()-len(events),"max_layer_mass_error":np.max(abs(mass-actual)) if method=="T" else "NA"})
 return rows,peakrows,matchrows,mass,actual,groups
def plot_xz(date,items,xyz,layers,xe,ze,active=False):
 style();sel=(("G","wide"),("T","wide"),("T","local1"),("T","local3"));zlim=(layers[5]["bottom_z_m"],layers[1]["top_z_m"]) if active else (layers[-1]["bottom_z_m"],layers[7]["top_z_m"]);m=np.array([(1<=assign_layer(z,layers)<=5) if active else assign_layer(z,layers)>=7 for z in xyz[:,2]]);q=xyz[m] if m.any() else xyz;xlim=(max(-50,q[:,0].min()-60),min(1470,q[:,0].max()+60));vals=[items[k].sum(1)/(np.diff(ze)[:,None]*np.diff(xe)[None,:]) for k in sel];vmax=max(x.max() for x in vals);fig,axs=plt.subplots(2,2,figsize=(15.8/2.54,13.5/2.54),layout="constrained")
 for ax,k,a in zip(axs.flat,sel,vals):
  im=ax.pcolormesh(xe,ze,a,cmap="Blues",vmin=0,vmax=vmax,shading="flat",rasterized=False);ax.scatter(xyz[:,0],xyz[:,2],s=13,facecolors="none",edgecolors="#b23b2a",lw=.7);common_layers(ax,layers,zlim);md=(items[k]/(np.diff(ze)[:,None,None]*25)).max();ax.set(xlim=xlim,ylim=zlim,xlabel="X坐标 / m",ylabel="Z坐标 / m",title=f"{k[0]} {k[1]}｜最大体积密度={md:.3g} 次/m³")
 fig.colorbar(im,ax=axs,pad=.02,label="XZ重构计数密度 /（次/m²）");fig.suptitle(f"{date} 单日C级计数场（完整域归一后局部显示）");save(fig,f"{DATES.index(date)+1:02d}_{date}_XZ_peak_comparison")
def extra_plots(allitems,allxyz,layers,xe,ye,ze,metrics):
 style();date="2021-03-20";sel=(("G","wide"),("T","wide"),("T","local1"),("T","local3"));li=12;lid=np.array([assign_layer(z,layers) for z in (ze[:-1]+ze[1:])/2]);vals=[allitems[date][k][lid==li].sum(0)/25 for k in sel];vmax=max(x.max() for x in vals);fig,axs=plt.subplots(2,2,figsize=(15.8/2.54,12/2.54),layout="constrained")
 for ax,k,a in zip(axs.flat,sel,vals):im=ax.pcolormesh(xe,ye,a,cmap="Blues",vmin=0,vmax=vmax,shading="flat");ax.scatter(allxyz[date][:,0],allxyz[date][:,1],s=12,facecolors="none",edgecolors="#b23b2a");ax.set(xlabel="X坐标 / m",ylabel="Y坐标 / m",title=f"{k[0]} {k[1]}")
 fig.colorbar(im,ax=axs,label="L18层内XY积分计数密度 /（次/m²）");fig.suptitle("2021-03-20 L18（3上煤）层内XY积分：宽核是否合并热点");save(fig,"06_2021-03-20_L18_XY")
 style();fig,axs=plt.subplots(1,2,figsize=(15.8/2.54,9/2.54),sharey=True,layout="constrained");zc=(ze[:-1]+ze[1:])/2
 for ax,date in zip(axs,("2022-08-08","2023-06-30")):
  for k,c in zip(sel,("#999","#555","#3b82b6","#c65b3d")):ax.step(allitems[date][k].sum((1,2))/np.diff(ze),zc,where="mid",label=f"{k[0]} {k[1]}",color=c,lw=.85)
  ax.axhline(allxyz[date][0,2],color="#b23b2a",ls="--",lw=.8);common_layers(ax,layers,(layers[-1]["bottom_z_m"],layers[7]["top_z_m"]));ax.set(ylim=(layers[-1]["bottom_z_m"],layers[7]["top_z_m"]),xlabel="Z向计数密度 /（次/m）",title=date)
 axs[0].set_ylabel("Z坐标 / m");axs[0].legend(frameon=False);save(fig,"07_single_event_local_Z_steps")
 style();fig,axs=plt.subplots(1,2,figsize=(15.8/2.54,8.5/2.54),layout="constrained");q=[r for r in metrics if r["threshold_fraction"]==.05 and r["tolerance_m"]==20]
 for m,c in (("G","#777"),("T","#2f7fae")):
  z=[r for r in q if r["method"]==m];labels=[s[0] for s in SCALES];axs[0].plot(range(4),[np.mean([r["topM_event_count_recall"] for r in z if r["scale"]==x]) for x in labels],marker="o",label=m,color=c);axs[1].plot(range(4),[np.mean([r["match_rate"] for r in z if r["scale"]==x]) for x in labels],marker="o",label=m,color=c)
 for ax,title in zip(axs,("前M格找回的原始事件计数比例","峰—来源组匹配率（5%阈值，20m）")):ax.set_xticks(range(4),[x[0] for x in SCALES]);ax.set_ylim(0,1.03);ax.set_title(title);ax.set_xlabel("固定尺度配置");ax.grid(lw=.3,alpha=.3)
 axs[0].set_ylabel("比例");axs[0].legend(frameon=False);save(fig,"08_scale_peak_metric_summary")
def main():
 t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);data=build_data();layers=load_layers();xe,ye,z0=data.x_edges,data.y_edges,data.z_edges;ze=np.unique(np.round(np.r_[z0,[x["top_z_m"] for x in layers],[x["bottom_z_m"] for x in layers]],8));byday={str(d):data.events[i] for i,d in enumerate(data.days)};events={d:[e for e in byday[d] if e[0]==2] for d in DATES};assert sum(map(len,events.values()))==31 and all(not any(e[0]==3 for e in byday[d]) for d in DATES)
 configs=[{"method":m,"scale":s,"hxy_m":h,"hz_m":z} for s,h,z in SCALES for m in METHODS];(OUT/"method_config.json").write_text(json.dumps({"configs":configs,"dates":DATES,"level":"C","D_events":0,"peak_rules":{"neighborhood":"26","plateau":"connected equal maxima merged","nms":"same layer 5m","thresholds":[.01,.05],"matching":"same layer one-to-one; maximize count then minimize distance"}},ensure_ascii=False,indent=2),encoding="utf8")
 case=[]
 for d,ev in events.items():
  occ=occupied(ev,xe,ye,z0,layers);case.append({"date":d,"events":len(ev),"nonzero_original_5m_cells":len(occ),"max_count_per_cell":max(occ.values()),"cells_count_gt1":sum(v>1 for v in occ.values())})
 write_csv(OUT/"case_summary.csv",case);metrics=[];peaks=[];matches=[];ret=[];lm=[];allitems={};allxyz={};cache={"x_edges":xe,"y_edges":ye,"z_edges":ze};groups_out=[]
 for di,d in enumerate(DATES,1):
  allitems[d]={}
  for s,h,z in SCALES:
   ff,parts=fields(events[d],xe,ye,ze,h,z,layers);allxyz[d]=parts[0]
   for m in METHODS:
    f=ff[m];allitems[d][(m,s)]=f;ret+=local_retention(d,events[d],m,s,parts,xe,ye,ze);a,p,mm,mass,actual,groups=evaluate(d,events[d],m,s,f,parts,xe,ye,ze,z0,layers);metrics+=a;peaks+=p;matches+=mm
    for li,L in enumerate(layers):lm.append({"date":d,"method":m,"scale":s,"layer":f"L{L['layer']:02d}","lithology":L["lithology"],"actual":int(actual[li]),"mass":mass[li],"minus_actual":mass[li]-actual[li]})
    cache[f"{d}_{m}_{s}_XZ"]=f.sum(1);cache[f"{d}_{m}_{s}_YZ"]=f.sum(2);cache[f"{d}_{m}_{s}_Z"]=f.sum((1,2))
   if s=="wide":groups_out += [{"date":d,**g} for g in groups]
  plot_xz(d,allitems[d],allxyz[d],layers,xe,ze,d=="2023-07-05");print(f"[{di}/5] {d}：8配置及主图完成",flush=True)
 write_csv(OUT/"event_local_retention.csv",ret);write_csv(OUT/"reconstruction_metrics.csv",metrics);write_csv(OUT/"detected_peaks.csv",peaks);write_csv(OUT/"peak_matches.csv",matches);write_csv(OUT/"layer_mass.csv",lm);write_csv(OUT/"source_groups.csv",groups_out);np.savez_compressed(OUT/"plot_cache.npz",**cache);extra_plots(allitems,allxyz,layers,xe,ye,ze,metrics)
 # 真实组计数—匹配峰强：只有计数变化且至少3个匹配时才给Spearman，否则NA。
 rel=[]
 from scipy.stats import spearmanr
 for m in METHODS:
  for s,_,_ in SCALES:
   q=[r for r in matches if r["method"]==m and r["scale"]==s and r["threshold_fraction"]==.05 and r["tolerance_m"]==20];counts=[r["group_count"] for r in q];rho=float(spearmanr(counts,[r["peak_density_per_m3"] for r in q]).statistic) if len(q)>=3 and len(set(counts))>1 else "NA";rel.append({"method":m,"scale":s,"matched_n":len(q),"distinct_group_counts":len(set(counts)),"spearman_count_vs_peak_density":rho})
 write_csv(OUT/"count_peak_relation.csv",rel)
 # 1/3/5重复事件线性响应直接使用同一单位核。
 u=next(iter(allitems["2022-08-08"].values()));lin=[{"duplicates":n,"total":float((n*u).sum()),"max_density_ratio_to_one":float((n*u).max()/u.max())} for n in (1,3,5)];write_csv(OUT/"synthetic_linearity.csv",lin)
 checks={"dates":5,"C_events":31,"D_events":0,"configs":8,"max_total_error":max(abs(float(r["total_error"])) for r in metrics),"max_T_layer_error":max(abs(float(r["max_layer_mass_error"])) for r in metrics if r["method"]=="T"),"min_mass":min(f.min() for d in allitems.values() for f in d.values()),"merge_error":max(abs(merge_original(f,ze,z0).sum()-f.sum()) for d in allitems.values() for f in d.values()),"synthetic_ratios":[r["max_density_ratio_to_one"] for r in lin]};assert max(checks["max_total_error"],checks["max_T_layer_error"],checks["merge_error"])<1e-10 and checks["min_mass"]>=0 and np.allclose(checks["synthetic_ratios"],[1,3,5]);(OUT/"numeric_check.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf8")
 # 报告仅陈述有限证据与取舍。
 cs={r["date"]:r for r in case};avg=lambda m,s,k:np.mean([float(r[k]) for r in metrics if r["method"]==m and r["scale"]==s and r["threshold_fraction"]==.05 and r["tolerance_m"]==20]);rr=lambda m,s,k:np.mean([float(r[k]) for r in ret if r["method"]==m and r["scale"]==s])
 report=f'''# 单日计数场保峰重构对照

只分析5天31条已发生C级事件；这5天D级均为0。G为完整域归一高斯，T为同核逐事件按规范层截断后归一。固定尺度为80/10、20/5、10/2.5、5/2.5 m；不是定位精度，也未按结果选正式带宽。

## 直接回答
1. **原80/10的摊平**：宽核平均自身10m内质量G={rr('G','wide','mass_within_10m'):.3f}、T={rr('T','wide','mass_within_10m'):.3f}；前M格事件计数找回G={avg('G','wide','topM_event_count_recall'):.3f}、T={avg('T','wide','topM_event_count_recall'):.3f}，表明宽核在这些案例中明显扩散。具体合并峰见5张XZ图及`detected_peaks.csv`。
2. **缩小尺度**：5/2.5下前M格事件计数找回G={avg('G','local3','topM_event_count_recall'):.3f}、T={avg('T','local3','topM_event_count_recall'):.3f}；热点更容易辨认，但距离小于网格/核分辨率的来源组仍可能合并。
3. **计数—峰强**：原5m格最大计数分别为{', '.join(d+':'+str(cs[d]['max_count_per_cell']) for d in DATES)}。真实案例关系仅在匹配样本有计数变化时报告于`count_peak_relation.csv`，否则为NA；不能跨不同层厚简单声称线性。人工同层同位置1/3/5重复测试严格得到1/3/5倍，只验证代码计数响应。
4. **同尺度T与G**：T消除跨层质量并逐层守恒，通常提高源层附近占比；同时在边界处截断归一会改变峰高。该差异是构造约束，不是岩体力学验证。
5. **小尺度取舍**：更接近原始稀疏计数并提高占据格/峰匹配，但显著减少平滑、对网格和定位变化更敏感；重构得分提高不证明未来预测更好。
6. **下一轮候选**：20/5 m是预先固定矩阵中的中等折中候选，可与80/10和5/2.5同时进入后续有限标签对照；本轮不自动确定正式训练带宽。若目标是最大程度复现已发生点，5/2.5更直接；若需要平滑稳定性，20/5更保守。

峰在三维体积密度上按26邻域、平台合并、同层5m NMS检测；1%/5%阈值固定，阈值不是物理合格标准。匹配同层一对一，先最大数量再最小距离。XZ/YZ密度使用实际薄层厚度；守恒只对计数质量求和。逐层守恒是T的构造性质。170孔水平延伸、Z绝对基准、定位精度和监测完整性继续pending。
''';(OUT/"README_中文.md").write_text(report,encoding="utf8");(OUT/"captions_中文.md").write_text("图1—5：各日期G宽核、T宽核、T 20/5与T 5/2.5的XZ计数密度，共同色标，红圈为原始C事件。\n图6：2021-03-20 L18层内XY积分。\n图7：两个单事件煤层案例局部Z向阶梯密度。\n图8：固定尺度下占据格事件找回与峰匹配汇总。\n",encoding="utf8")
 files=sorted(x for x in OUT.rglob("*") if x.is_file() and x.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("".join(f"{sha(x)}  {x.relative_to(OUT).as_posix()}\n" for x in files),encoding="utf8");print(f"[完成] 8组图与全部表；{time.perf_counter()-t:.1f}s",flush=True)
if __name__=="__main__":main()