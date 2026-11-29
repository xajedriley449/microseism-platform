"""阶段A补齐：正式5m实际标签、实际多峰、层回并、有限扰动与案例图；不训练。"""
from __future__ import annotations
import csv,hashlib,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter,label
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;FIG=OUT/"figures"
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"stratified_count_reconstruction")]
from domain_data import build_data,cell_index
from kde_borehole170 import load_layers,assign_layer,layer_fractions
from reconstruct import gaussian_bin_mass
REP={"R":None,"G_narrow":("G",2.5,1.25),"G_mid":("G",5.,2.5),"T_narrow":("T",2.5,1.25),"T_mid":("T",5.,2.5)}
THRESH=(.001,.01,.05);TOLS=(5.,10.);PERT=(.5,1.,2.5)
def write(path,rows):
 rows=list(rows);path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 with path.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def merge_z(a,cut,formal):
 out=np.zeros((len(formal)-1,*a.shape[1:]),float);k=np.minimum(np.searchsorted(formal,(cut[:-1]+cut[1:])/2,side="right")-1,len(formal)-2)
 for i,j in enumerate(k):out[j]+=a[i]
 return out
def field(events,xe,ye,z5,zc,lid,kind,sxy,sz):
 if not events:return np.zeros((len(z5)-1,len(ye)-1,len(xe)-1)),np.zeros((len(zc)-1,len(ye)-1,len(xe)-1))
 xyz=np.array([[e[6],e[7],e[8]] for e in events]);px=gaussian_bin_mass(xe,xyz[:,0],sxy);py=gaussian_bin_mass(ye,xyz[:,1],sxy);pz=gaussian_bin_mass(zc,xyz[:,2],sz)
 if kind=="T":
  for i,e in enumerate(events):
   src=assign_layer(e[8],LAYERS);pz[i,lid!=src]=0;pz[i]/=pz[i].sum()
 cut=np.einsum("iz,iy,ix->zyx",pz,py,px,optimize=True);return merge_z(cut,zc,z5),cut
def raw(events,shape):
 q=np.zeros(shape,float)
 for e in events:q[e[1],e[2],e[3]]+=1
 return q
def peaks(q,xe,ye,ze,frac):
 vol=np.diff(ze)[:,None,None]*np.diff(ye)[None,:,None]*np.diff(xe)[None,None,:];den=q/vol
 if den.max()<=0:return []
 mx=maximum_filter(den,3,mode="constant",cval=-1);mask=(den==mx)&(den>=frac*den.max())&(den>0);lab,n=label(mask,np.ones((3,3,3),int));xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;out=[]
 for k in range(1,n+1):
  a=np.argwhere(lab==k);v=den[tuple(a.T)];j=a[np.lexsort((a[:,2],a[:,1],a[:,0],-v))[0]];out.append({"iz":int(j[0]),"iy":int(j[1]),"ix":int(j[2]),"x_m":xc[j[2]],"y_m":yc[j[1]],"z_m":zc[j[0]],"density_per_m3":den[tuple(j)],"plateau_cells":len(a)})
 keep=[]
 for p in sorted(out,key=lambda r:(-r["density_per_m3"],r["iz"],r["iy"],r["ix"])):
  if all(np.linalg.norm(np.array([p[x] for x in ("x_m","y_m","z_m")])-np.array([r[x] for x in ("x_m","y_m","z_m")]))>5 for r in keep):keep.append(p)
 return keep
def match(src,pk,tol):
 ns,npk=len(src),len(pk);P=1e6;C=np.full((ns+npk,ns+npk),1e12);C[ns:,npk:]=0
 for i,e in enumerate(src):
  C[i,npk+i]=P
  for j,p in enumerate(pk):
   d=np.linalg.norm(np.array(e[6:9])-np.array([p["x_m"],p["y_m"],p["z_m"]]))
   if d<=tol:C[i,j]=d
 for j in range(npk):C[ns+j,j]=P
 rr,cc=linear_sum_assignment(C);return [(i,j,C[i,j]) for i,j in zip(rr,cc) if i<ns and j<npk and C[i,j]<P]
def exact_cube(e,xe,ye,ze,sxy,sz,r,kind):
 vals=[]
 for axis,(x,edges,s) in enumerate(((e[6],xe,sxy),(e[7],ye,sxy),(e[8],ze,sz))):
  if axis==2 and kind=="T":
   L=LAYERS[assign_layer(x,LAYERS)];lo=max(edges[0],L["bottom_z_m"]);hi=min(edges[-1],L["top_z_m"]);den=ndtr((hi-x)/s)-ndtr((lo-x)/s);vals.append((ndtr((min(hi,x+r)-x)/s)-ndtr((max(lo,x-r)-x)/s))/den);continue
  den=ndtr((edges[-1]-x)/s)-ndtr((edges[0]-x)/s);vals.append((ndtr((min(edges[-1],x+r)-x)/s)-ndtr((max(edges[0],x-r)-x)/s))/den)
 return float(np.prod(vals))
def unit_axes(e,xe,ye,z5,cut,lid,cfg):
 kind,sxy,sz=cfg;ax=[gaussian_bin_mass(xe,[e[6]],sxy)[0],gaussian_bin_mass(ye,[e[7]],sxy)[0],gaussian_bin_mass(cut,[e[8]],sz)[0]]
 if kind=="T":src=assign_layer(e[8],LAYERS);ax[2][lid!=src]=0;ax[2]/=ax[2].sum()
 z=np.zeros(len(z5)-1);k=np.minimum(np.searchsorted(z5,(cut[:-1]+cut[1:])/2,side="right")-1,len(z5)-2)
 for i,j in enumerate(k):z[j]+=ax[2][i]
 return ax[0],ax[1],z
def layer_mass(q,frac):return np.einsum("l z,z y x->l",frac,q,optimize=True)
def case_plot(dt,ev,fields,xe,ye,ze,layers,n):
 FIG.mkdir(parents=True,exist_ok=True);xyz=np.array([[e[6],e[7],e[8]] for e in ev]);sel=list(REP);projs=[];pks={m:peaks(fields[m],xe,ye,ze,.01) for m in sel}
 for m in sel:projs += [fields[m].sum(1)/(np.diff(ze)[:,None]*5),fields[m].sum(2)/(np.diff(ze)[:,None]*5)]
 vmax=max(x.max() for x in projs);fig,axs=plt.subplots(5,4,figsize=(16,15),layout="constrained");xlim=(max(xe[0],xyz[:,0].min()-20),min(xe[-1],xyz[:,0].max()+20));ylim=(max(ye[0],xyz[:,1].min()-20),min(ye[-1],xyz[:,1].max()+20));zlim=(max(ze[0],xyz[:,2].min()-20),min(ze[-1],xyz[:,2].max()+20))
 for i,m in enumerate(sel):
  for j,(coord,a,h,key,labx,lim) in enumerate(((xe,projs[2*i],xyz[:,0],"x_m","X / m",xlim),(ye,projs[2*i+1],xyz[:,1],"y_m","Y / m",ylim))):
   for local in (0,1):
    ax=axs[i,2*j+local];im=ax.pcolormesh(coord,ze,a,cmap="Blues",vmin=0,vmax=vmax,shading="flat");ax.scatter(h,xyz[:,2],s=12,facecolors="none",edgecolors="#b23b2a",label="events");ax.scatter([p[key] for p in pks[m]],[p["z_m"] for p in pks[m]],s=14,marker="x",color="#111",label="peaks")
    for L in layers:ax.axhline(L["bottom_z_m"],color="#777",lw=.25,alpha=.4)
    if local:ax.set_xlim(lim);ax.set_ylim(zlim)
    ax.set(xlabel=labx,ylabel="Z / m",title=f"{m} {'XZ' if j==0 else 'YZ'} {'local' if local else 'full'}; peaks={len(pks[m])}")
 fig.colorbar(im,ax=axs,label="projected count density / count m-2");fig.suptitle(f"{dt} formal-5m actual labels; N={len(ev)}; shared scale; red=catalog, black=1% peaks")
 for ext in ("png","pdf"):fig.savefig(FIG/f"{n}_{dt}_actual_labels.{ext}",dpi=600 if ext=="png" else None,facecolor="white")
 plt.close(fig)
def figures_only():
 d=build_data();global LAYERS;LAYERS=load_layers();xe,ye,z5=d.x_edges,d.y_edges,d.z_edges;cut=np.unique(np.round(np.r_[z5,[x["top_z_m"] for x in LAYERS],[x["bottom_z_m"] for x in LAYERS]],8));lid=np.array([assign_layer(z,LAYERS) for z in (cut[:-1]+cut[1:])/2]);dates=[]
 with (OUT/"case_selection.csv").open(encoding="utf-8-sig") as f:dates=[r["date"] for r in csv.DictReader(f)]
 groups=[dates[:2],dates[2:4],dates[4:6]]
 for gi,g in enumerate([x for x in groups if x],1):
  for di,dt in enumerate(g,1):
   i=int(np.where(d.days.astype(str)==dt)[0][0]);ev=[e for e in d.events[i] if e[0] in (2,3)];fs={"R":raw(ev,(len(z5)-1,len(ye)-1,len(xe)-1))}
   for m,cfg in REP.items():
    if cfg:fs[m],_=field(ev,xe,ye,z5,cut,lid,*cfg)
   case_plot(dt,ev,fs,xe,ye,z5,LAYERS,f"{gi}_{di}")
 files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt" and p.suffix!=".log" and "__pycache__" not in p.parts);(OUT/"SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}\n" for p in files),encoding="utf8")
def main():
 t=time.perf_counter();OUT.mkdir(exist_ok=True);d=build_data();global LAYERS;LAYERS=load_layers();xe,ye,z5=d.x_edges,d.y_edges,d.z_edges;cut=np.unique(np.round(np.r_[z5,[x["top_z_m"] for x in LAYERS],[x["bottom_z_m"] for x in LAYERS]],8));lid=np.array([assign_layer(z,LAYERS) for z in (cut[:-1]+cut[1:])/2]);frac=layer_fractions(z5,LAYERS);ids=np.r_[d.splits["train"],d.splits["validation"]];split={int(i):("train" if i in set(d.splits["train"]) else "validation") for i in ids};days=[(int(i),str(d.days[i]),[e for e in d.events[i] if e[0] in (2,3)]) for i in ids];active=[x for x in days if x[2]]
 # 冻结案例依据只看原始事件：最近同级点对、最高C+D日、最靠层界日、首个含D日。
 nearest=(1e99,None);mx=max(active,key=lambda x:len(x[2]));near=(1e99,None);firstD=next(x for x in active if any(e[0]==3 for e in x[2]))
 for x in active:
  ev=x[2]
  for a in range(len(ev)):
   z=ev[a][8];dd=min(abs(z-L["top_z_m"]) for L in LAYERS)+0
   dd=min(min(abs(z-L["top_z_m"]),abs(z-L["bottom_z_m"])) for L in LAYERS)
   if dd<near[0]:near=(dd,x)
   for b in range(a):
    if ev[a][0]==ev[b][0]:
     q=np.linalg.norm(np.array(ev[a][6:9])-np.array(ev[b][6:9]));
     if q<nearest[0]:nearest=(q,x)
 reasons=defaultdict(list)
 for name,x in (("同级最近点对",nearest[1]),("最高C+D计数",mx),("最靠层界",near[1]),("首个含D日",firstD)):reasons[x[1]].append(name)
 case_dates=list(reasons)[:6];write(OUT/"case_selection.csv",[{"date":x,"reasons":";".join(reasons[x])} for x in case_dates])
 zero=[]
 for sp,idx in (("train",d.splits["train"]),("validation",d.splits["validation"])):
  i=next(int(j) for j in idx if not any(e[0] in (2,3) for e in d.events[j]));zero.append({"split":sp,"date":str(d.days[i]),"label_mass":0,"note":"目录无C/D记录；不等于证实真实无震"})
 write(OUT/"zero_label_days.csv",zero)
 peakrows=[];metrics=[];fail=[];layers_out=[];cube=[];case_fields={}
 for ii,(i,dt,all_ev) in enumerate(active,1):
  levels={"C":[e for e in all_ev if e[0]==2],"D":[e for e in all_ev if e[0]==3],"C+D":all_ev};cache={}
  for lev,ev in levels.items():
   if not ev:continue
   fs={"R":raw(ev,(len(z5)-1,len(ye)-1,len(xe)-1))}
   cuts={}
   for m,cfg in REP.items():
    if cfg:fs[m],cuts[m]=field(ev,xe,ye,z5,cut,lid,*cfg)
   if lev=="C+D" and dt in case_dates:case_fields[dt]=(ev,fs)
   actual=np.bincount([assign_layer(e[8],LAYERS) for e in ev],minlength=15)
   for m,q in fs.items():
    formal=layer_mass(q,frac);strict=actual.astype(float) if m=="R" else np.array([cuts[m][lid==l].sum() for l in range(15)])
    for l,L in enumerate(LAYERS):layers_out.append({"split":split[i],"date":dt,"level":lev,"method":m,"layer":f"L{L['layer']:02d}","actual":actual[l],"strict_cut_mass":strict[l],"formal5_uniform_reconstructed_mass":formal[l],"formal_minus_actual":formal[l]-actual[l],"total5":q.sum()})
    for fr in THRESH:
     pk=peaks(q,xe,ye,z5,fr)
     for j,p in enumerate(pk):peakrows.append({"split":split[i],"date":dt,"level":lev,"method":m,"threshold_fraction":fr,"peak_id":j,**p})
     occ={(e[1],e[2],e[3]) for e in ev}
     for tol in TOLS:
      mm=match(ev,pk,tol);matched={a for a,_,_ in mm};matched_cells={(ev[a][1],ev[a][2],ev[a][3]) for a in matched};metrics.append({"split":split[i],"date":dt,"level":lev,"method":m,"threshold_fraction":fr,"tolerance_m":tol,"events":len(ev),"unique_occupied_cells":len(occ),"peaks":len(pk),"TP_event_upper":len(mm),"FP_event_upper":len(pk)-len(mm),"FN_event_upper":len(ev)-len(mm),"precision_event_upper":len(mm)/len(pk) if pk else 0,"recall_event_upper":len(mm)/len(ev),"matched_distance_mean_m":np.mean([x[2] for x in mm]) if mm else "NA","TP_unique_cells":len(matched_cells),"FN_unique_cells":len(occ-matched_cells),"unique_cell_recall":len(matched_cells)/len(occ)})
      for a,e in enumerate(ev):
       if a not in matched:fail.append({"split":split[i],"date":dt,"level":lev,"method":m,"threshold_fraction":fr,"tolerance_m":tol,"source_row":e[5],"x_m":e[6],"y_m":e[7],"z_m":e[8]})
   # 连续边界精确立方质量，仅四核代表。
   for e in ev:
    for m,cfg in REP.items():
     if cfg:
      for r in (5.,10.):cube.append({"date":dt,"level":lev,"source_row":e[5],"method":m,"half_width_m":r,"continuous_cube_mass":exact_cube(e,xe,ye,z5,cfg[1],cfg[2],r,cfg[0]),"definition":"finite-domain continuous interval integral; T conditions Z on assigned canonical layer"})
  if ii%50==0:print(f"实际标签 {ii}/{len(active)} 日",flush=True)
 write(OUT/"actual_peaks.csv",peakrows);write(OUT/"actual_peak_metrics_daily.csv",metrics);write(OUT/"unmatched_events.csv",fail);write(OUT/"formal5_layer_reconstruction.csv",layers_out);write(OUT/"continuous_cube_mass.csv",cube)
 # 汇总与近邻支持。
 summary=[]
 for sp in ("train","validation"):
  for lev in ("C","D","C+D"):
   for m in REP:
    for fr in THRESH:
     for tol in TOLS:
      q=[r for r in metrics if r["split"]==sp and r["level"]==lev and r["method"]==m and r["threshold_fraction"]==fr and r["tolerance_m"]==tol]
      if q:
       summary.append({"split":sp,"level":lev,"method":m,"threshold_fraction":fr,"tolerance_m":tol,"days":len(q),"events":sum(r["events"] for r in q),"macro_precision":np.mean([r["precision_event_upper"] for r in q]),"macro_recall":np.mean([r["recall_event_upper"] for r in q]),"event_weighted_recall":sum(r["TP_event_upper"] for r in q)/sum(r["events"] for r in q),"total_FP":sum(r["FP_event_upper"] for r in q),"unique_cell_recall":sum(r["TP_unique_cells"] for r in q)/sum(r["unique_occupied_cells"] for r in q),"matched_distance_mean_m":np.mean([r["matched_distance_mean_m"] for r in q if r["matched_distance_mean_m"]!="NA"]) if any(r["matched_distance_mean_m"]!="NA" for r in q) else "NA"})
 write(OUT/"actual_peak_summary.csv",summary)
 support=[]
 for i,dt,ev in active:
  for a,e in enumerate(ev):
   ds=[np.linalg.norm(np.array(e[6:9])-np.array(f[6:9])) for b,f in enumerate(ev) if b!=a and f[0]==e[0]]
   support.append({"split":split[i],"date":dt,"source_row":e[5],"level":"C" if e[0]==2 else "D","nearest_same_level_m":min(ds) if ds else "NA","within10":bool(ds and min(ds)<=10),"within20":bool(ds and min(ds)<=20)})
 write(OUT/"nearest_neighbor_support.csv",support)
 # 单事件正式5m扰动：R/G/T四代表；域外不裁剪。
 pert=[]
 for i,dt,evs in active:
  for e in evs:
   for axis,idx,edges in (("X",6,xe),("Y",7,ye),("Z",8,z5)):
    for a in PERT:
     for sign in (-1,1):
      ee=list(e);ee[idx]+=sign*a;inside=xe[0]<=ee[6]<=xe[-1] and ye[0]<=ee[7]<=ye[-1] and z5[0]<=ee[8]<=z5[-1]
      for m,cfg in REP.items():
       if not inside:pert.append({"source_row":e[5],"method":m,"axis":axis,"signed_perturbation_m":sign*a,"inside_domain":False,"stratum":"outside_domain","tv":"NA","peak_shift_m":"NA","layer_mass_l1":"NA"});continue
       if m=="R":
        i0=(e[1],e[2],e[3]);i1=(cell_index(ee[8],z5),cell_index(ee[7],ye),cell_index(ee[6],xe));tv=float(i0!=i1);p0=np.array([(xe[e[3]]+xe[e[3]+1])/2,(ye[e[2]]+ye[e[2]+1])/2,(z5[e[1]]+z5[e[1]+1])/2]);p1=np.array([(xe[i1[2]]+xe[i1[2]+1])/2,(ye[i1[1]]+ye[i1[1]+1])/2,(z5[i1[0]]+z5[i1[0]+1])/2]);lm0=frac[:,e[1]];lm1=frac[:,i1[0]]
       else:
        a0=unit_axes(e,xe,ye,z5,cut,lid,cfg);a1=unit_axes(tuple(ee),xe,ye,z5,cut,lid,cfg);aa={"X":0,"Y":1,"Z":2}[axis];tv=.5*np.abs(a1[aa]-a0[aa]).sum();centers=((xe[:-1]+xe[1:])/2,(ye[:-1]+ye[1:])/2,(z5[:-1]+z5[1:])/2);p0=np.array([centers[k][np.argmax(a0[k])] for k in range(3)]);p1=np.array([centers[k][np.argmax(a1[k])] for k in range(3)]);lm0=frac@a0[2];lm1=frac@a1[2]
       src0=assign_layer(e[8],LAYERS);src1=assign_layer(ee[8],LAYERS);dist=min(min(abs(e[8]-L["top_z_m"]),abs(e[8]-L["bottom_z_m"])) for L in LAYERS);stratum="cross_boundary" if src0!=src1 else "near_boundary" if dist<=2.5 else "within_layer"
       pert.append({"source_row":e[5],"method":m,"axis":axis,"signed_perturbation_m":sign*a,"inside_domain":True,"stratum":stratum,"tv":tv,"peak_shift_m":np.linalg.norm(p1-p0),"layer_mass_l1":np.abs(lm1-lm0).sum()})
 write(OUT/"single_event_perturbation.csv",pert)
 # 最多3组图；每组最多2日。
 groups=[case_dates[:2],case_dates[2:4],case_dates[4:6]]
 for gi,g in enumerate([x for x in groups if x],1):
  for di,dt in enumerate(g,1):case_plot(dt,*case_fields[dt],xe,ye,z5,LAYERS,f"{gi}_{di}")
 config={"representations":REP,"threshold_fractions":THRESH,"matching_tolerance_m":TOLS,"peak":"formal 5m density; 26-neighbor; connected plateau; 5m NMS","case_reasons":dict(reasons),"zero_days":zero,"source_sha256":d.metadata["source_sha256"]};(OUT/"completion_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf8")
 # 具体阶段B仅计划。
 plan={"status":"planned_not_started","existing_model":"StructuredXYZModel; unchanged capacity/grid/splits","inputs":[{"id":"raw_history","channels":"existing D-9..D-1 raw history projections; no Gaussian; unchanged background"},{"id":"G_narrow_history","channels":"same channel count; event history represented by G σXY=2.5m, σZ=1.25m on existing XYZ/XZ/YZ where present; NA for projections absent in existing model"}],"labels":[{"id":"R","meaning":"formal 5m raw counts"},{"id":"G_narrow","sigma_xy_m":2.5,"sigma_z_m":1.25,"meaning":"expected finite-domain smoothed count"},{"id":"G_mid","sigma_xy_m":5.0,"sigma_z_m":2.5,"meaning":"expected finite-domain smoothed count"},{"id":"T_mid","sigma_xy_m":5.0,"sigma_z_m":2.5,"meaning":"formal-5m scalar after strict cut-grid layer restriction; does not strictly recover thin-layer mass after merge"}],"seeds":[42,43,44],"upper_bound_runs":24,"first_round_objective":"direct Q supervision only: L=count_NLL + sum_g N_g * CE(Q_g/N_g,p_g) / max(sum_g N_g,1); zero-count levels contribute count term only; no rho search, no new head","output_semantics":"mu_g and p_g define expected count intensity lambda_g=mu_g*p_g in the selected label representation","decoder":"26-neighbor density peaks, connected plateaus, 5m NMS; threshold selected on training only from fixed {0.1%,1%,5%}; never use target-day N or layer counts","fit_check":{"dates":"first 8 nonzero training C/D days plus the frozen train zero-label day","max_updates":300,"success":"mass finite and >=0; count relative error <=1%; Q CE decreases >=20%; no NaN; raw-event 10m recall does not fall below initialization","failure":"any success condition fails; diagnostic only, not prediction evidence"},"formal_training":{"max_epochs":50,"early_stop_patience":8,"epoch_selection":"2022 common raw-event lexicographic: maximize C+D event-weighted recall at fixed threshold/tolerance, then minimize FP/event, matched distance, count MAE, layer error, then NLL; D listed only","comparison":"cross-Q training loss never ranks labels; if precision/recall within 0.01 and distance within 1m, prefer less diffusion then R; allow R win or indistinguishable"},"resource_note":"24-run upper bound; prior project logs show roughly 18–20 minutes/run for related model, but this is not a completion-time promise and no run is started"};(OUT/"STAGE_B_REVIEW_PLAN.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding="utf8")
 # 结论与清单。
 q=[r for r in summary if r["threshold_fraction"]==.01 and r["tolerance_m"]==10 and r["level"]=="C+D"]
 lines=["# 阶段A实际标签补齐","",f"覆盖194个既定事件日；仅R、G/T窄与中等5种冻结表示。旧32组结果未重跑或覆盖。","","实际多峰结果见`actual_peak_summary.csv`；同格多事件同时报告逐事件上限与唯一占据格恢复，未虚构拆峰。T在切分网格严格守层，但回并正式5m单标量后按体素均匀分摊不能保证薄层质量，这是真实表示限制。","","1%阈值、10m匹配的训练/验证C+D摘要："]+[f"- {r['split']} {r['method']}: 召回={r['event_weighted_recall']:.3f}, FP={r['total_FP']}, 唯一格召回={r['unique_cell_recall']:.3f}, 匹配距离={r['matched_distance_mean_m']}" for r in q]+["","扰动是±0.5/1/2.5m数值情景，不是实测定位误差。案例日期只按原始事件冻结，图使用正式5m场与共同色标。阶段B方案仅待审，未训练。Z绝对基准、监测完整性与未知三维地质继续pending。"]
 (OUT/"README_中文.md").write_text("\n".join(lines),encoding="utf8")
 files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt" and p.suffix!=".log" and "__pycache__" not in p.parts);(OUT/"SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}\n" for p in files),encoding="utf8");print(f"补齐完成 {time.perf_counter()-t:.1f}s",flush=True)
if __name__=="__main__":figures_only() if "--figures-only" in sys.argv else main()