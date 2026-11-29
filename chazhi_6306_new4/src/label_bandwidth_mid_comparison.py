"""Four-group mid-bandwidth diagnostic comparison; the completed narrow group is read-only."""
from __future__ import annotations
import csv,hashlib,json,os,random,time,traceback
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fouryear_data import build_data
from run_fouryear_threeview import z_geometry
from run_fouryear_xyz_projection import dense_prob
from label_bandwidth_stage_b import Targets,axis_mass,peaks,match_points,state_hash,lock_gpu
from label_bandwidth_decoder_v2 import LabelBandwidthDecoderV2
from label_bandwidth_decoder_fit_once import Cache,evaluate,copy_state,truth_counts
from mining_features import build as mining_build

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/label_bandwidth_stage_b/mid_bandwidth_comparison_v1";NARROW=ROOT/"results/label_bandwidth_stage_b/decoder_nine_day_fit_once/hash_fixed_attempt";TASK="decoder_mid_bandwidth_comparison_v1"
GROUPS=(("G_5_2p5",5.,2.5),("G_5_5",5.,5.),("G_10_2p5",10.,2.5),("G_10_5",10.,5.));ALL=(("G_2p5_1p25",2.5,1.25),)+GROUPS
def atomic(p,x):q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8");q.replace(p)
def write_csv(p,rows):
 if not rows:return
 with p.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def seed():random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

class GaussianTargets:
 def __init__(self,data,ze,sxy,sz):
  if (sxy,sz) not in {(2.5,1.25),(5.,2.5),(5.,5.),(10.,2.5),(10.,5.),(20.,5.),(40.,5.),(80.,5.)}:raise ValueError("unknown Gaussian target")
  self.data=data;self.ze=ze;self.sxy=float(sxy);self.sz=float(sz);self.cache={}
 def axes(self,e,_=None):
  key=(e[5],self.sxy,self.sz)
  if key not in self.cache:self.cache[key]=(axis_mass(self.data.x_edges,e[6],self.sxy),axis_mass(self.data.y_edges,e[7],self.sxy),axis_mass(self.ze,e[8],self.sz))
  return self.cache[key]
 def loss(self,mu,lxy,lrz,ids,_=None):
  n=torch.zeros((len(ids),4),device=mu.device);pos=torch.zeros_like(n)
  for b,i in enumerate(map(int,ids)):
   for e in self.data.events[i]:
    g,w=e[0],float(e[4]);n[b,g]+=w
    if g<2:pos[b,g]-=w*(lxy[b,g,e[2],e[3]]+lrz[b,g,e[1],e[2],e[3]])
    else:
     px,py,pz=self.axes(e);tx=torch.as_tensor(px,device=mu.device);ty=torch.as_tensor(py,device=mu.device);tz=torch.as_tensor(pz,device=mu.device);qxy=ty[:,None]*tx[None,:];pos[b,g]-=w*((qxy*lxy[b,g]).sum()+torch.einsum("z,y,x,zyx->",tz,ty,tx,lrz[b,g]))
  return mu.float()-n*mu.float().log(),pos,n
 def aggregate(self,ids,_=None,levels=(2,3)):
  out={}
  for i in map(int,ids):
   for g in levels:
    q=np.zeros((len(self.ze)-1,len(self.data.y_edges)-1,len(self.data.x_edges)-1),np.float64)
    for e in self.data.events[i]:
     if e[0]==g:
      px,py,pz=self.axes(e);q+=float(e[4])*np.einsum("z,y,x->zyx",pz,py,px,optimize=True)
    if q.sum()>0:out[(i,g)]=q
  return out

def model_for(data,ze,thick,agg,means,dev):
 xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;zc=(ze[:-1]+ze[1:])/2
 return LabelBandwidthDecoderV2(data.areas,data.areas.sum(0)>0,data.areas.sum(1)>0,thick>0,agg,thick,xc,yc,zc,means,"direct","on",42).to(dev)
def label_check(data,ze,ids):
 old=Targets(data,ze);checks=[]
 for name,sx,sz,legacy in (("narrow",2.5,1.25,"G_narrow"),("mid",5.,2.5,"G_mid")):
  new=GaussianTargets(data,ze,sx,sz);mx=0.
  for i in ids:
   for e in data.events[i]:
    if e[0]>=2:
     for a,b in zip(new.axes(e),old.axes(e,legacy)):mx=max(mx,float(np.max(np.abs(a-b))))
  checks.append({"check":name,"max_abs_axis_difference":mx,"pass":mx<=1e-7})
 distinct=[]
 e=next(e for i in ids for e in data.events[i] if e[0]>=2)
 arr=[]
 for name,sx,sz in ALL:
  axes=GaussianTargets(data,ze,sx,sz).axes(e);arr.append(np.concatenate(axes));checks.append({"check":name,"finite":all(np.isfinite(x).all() for x in axes),"nonnegative":all((x>=0).all() for x in axes),"axis_mass_error":max(abs(float(x.sum())-1) for x in axes)})
 for i in range(len(arr)):
  for j in range(i):distinct.append(not np.array_equal(arr[i],arr[j]))
 return {"checks":checks,"legacy_equivalence_pass":all(x["pass"] for x in checks[:2]),"all_candidates_distinct":all(distinct),"pass":all(x["pass"] for x in checks[:2]) and all(distinct) and all(x.get("finite",True) and x.get("nonnegative",True) and x.get("axis_mass_error",0)<=1e-6 for x in checks)}

def ball_mask(data,ze,events,r):
 xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;zc=(ze[:-1]+ze[1:])/2;mask=np.zeros((len(zc),len(yc),len(xc)),bool)
 for e in events:mask|=((zc[:,None,None]-e[8])**2+(yc[None,:,None]-e[7])**2+(xc[None,None,:]-e[6])**2<=r*r)
 return mask
def common_metrics(model,target,cache,mining,data,ze,ids):
 sums={g:{"nll":0.,"w":0.,"m10":0.,"m20":0.,"q10":0.,"q20":0.,"days":0.,"mu_empty":[]} for g in (2,3)};tp=fp=fn=0;dist=[]
 model.eval()
 with torch.no_grad():
  for i in ids:
   mu,lxy,lrz=model(*cache.batch([i],mining));mu,p=dense_prob(mu,lxy,lrz);m=mu[0].cpu().numpy();pp=p[0].cpu().numpy();qs=target.aggregate([i]);evall=[e for e in data.events[i] if e[0] in (2,3)];pred=peaks(m[2]*pp[2]+m[3]*pp[3],data.x_edges,data.y_edges,ze);mm=match_points(evall,pred,10.);tp+=len(mm);fp+=len(pred)-len(mm);fn+=len(evall)-len(mm);dist += [x[2] for x in mm]
   for g in (2,3):
    ev=[e for e in evall if e[0]==g]
    if not ev:sums[g]["mu_empty"].append(float(m[g]));continue
    w=sum(float(e[4]) for e in ev);sums[g]["w"]+=w;sums[g]["days"]+=len(ev)
    sums[g]["nll"]+=sum(-float(e[4])*(float(lxy[0,g,e[2],e[3]])+float(lrz[0,g,e[1],e[2],e[3]])) for e in ev)
    q=qs[(i,g)]/w
    for r,key in ((10,"10"),(20,"20")):
     mask=ball_mask(data,ze,ev,r);sums[g]["m"+key]+=len(ev)*float(pp[g][mask].sum());sums[g]["q"+key]+=len(ev)*float(q[mask].sum())
 def level(g):
  s=sums[g];return {"raw_event_nll":s["nll"]/max(1,s["w"]),"pred_mass_ball10":s["m10"]/max(1,s["days"]),"pred_mass_ball20":s["m20"]/max(1,s["days"]),"label_mass_ball10":s["q10"]/max(1,s["days"]),"label_mass_ball20":s["q20"]/max(1,s["days"]),"mean_mu_empty_days":float(np.mean(s["mu_empty"])) if s["mu_empty"] else None}
 C,D=level(2),level(3);wc,wd=sums[2]["w"],sums[3]["w"]
 CD={k:(C[k]*wc+D[k]*wd)/max(1,wc+wd) for k in ("raw_event_nll","pred_mass_ball10","pred_mass_ball20","label_mass_ball10","label_mass_ball20")};return {"C":C,"D":D,"CD":CD,"peak_tp":tp,"peak_fp":fp,"peak_fn":fn,"peak_f1":2*tp/max(1,2*tp+fp+fn),"matched_distance_median_m":float(np.median(dist)) if dist else None,"matched_distances_m":dist}

def projections(model,target,cache,mining,data,ze,i):
 model.eval()
 with torch.no_grad():mu,lxy,lrz=model(*cache.batch([i],mining));mu,p=dense_prob(mu,lxy,lrz)
 q=sum(target.aggregate([i]).values());f=float(mu[0,2])*p[0,2].cpu().numpy()+float(mu[0,3])*p[0,3].cpu().numpy();return q,f
def plot_grid(fields,data,ze,events,path,title):
 xmin=max(data.x_edges[0],min(e[6] for e in events)-30);xmax=min(data.x_edges[-1],max(e[6] for e in events)+30);ymin=max(data.y_edges[0],min(e[7] for e in events)-30);ymax=min(data.y_edges[-1],max(e[7] for e in events)+30);zmin=max(ze[0],min(e[8] for e in events)-30);zmax=min(ze[-1],max(e[8] for e in events)+30)
 ix=np.flatnonzero(((data.x_edges[:-1]+data.x_edges[1:])/2>=xmin)&((data.x_edges[:-1]+data.x_edges[1:])/2<=xmax));iy=np.flatnonzero(((data.y_edges[:-1]+data.y_edges[1:])/2>=ymin)&((data.y_edges[:-1]+data.y_edges[1:])/2<=ymax));iz=np.flatnonzero(((ze[:-1]+ze[1:])/2>=zmin)&((ze[:-1]+ze[1:])/2<=zmax));vmax=max(float(a.max()) for a in fields.values());fig,ax=plt.subplots(3,5,figsize=(20,10),constrained_layout=True)
 for c,(name,a) in enumerate(fields.items()):
  views=((data.x_edges[ix[0]:ix[-1]+2],data.y_edges[iy[0]:iy[-1]+2],a[:,iy[0]:iy[-1]+1,ix[0]:ix[-1]+1].sum(0),6,7,"XY"),(data.x_edges[ix[0]:ix[-1]+2],ze[iz[0]:iz[-1]+2],a[iz[0]:iz[-1]+1,:,ix[0]:ix[-1]+1].sum(1),6,8,"XZ"),(data.y_edges[iy[0]:iy[-1]+2],ze[iz[0]:iz[-1]+2],a[iz[0]:iz[-1]+1,iy[0]:iy[-1]+1,:].sum(2),7,8,"YZ"))
  inside=float(a[np.ix_(iz,iy,ix)].sum());outside=1-inside/max(1e-30,float(a.sum()))
  for r,(xe,ye,z,xi,yi,label) in enumerate(views):im=ax[r,c].pcolormesh(xe,ye,z,shading="flat",vmin=0,vmax=vmax,cmap="viridis");ax[r,c].scatter([e[xi] for e in events],[e[yi] for e in events],s=10,facecolors="none",edgecolors="r");ax[r,c].set_title(f"{name} {label}\noutside={outside:.3f}")
 fig.colorbar(im,ax=ax,label="count / projected cell");fig.suptitle(title);fig.savefig(path,dpi=160,facecolor="white");plt.close(fig)

def run():
 OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();budget=float(os.environ.get("RUN_BUDGET_SECONDS","880"));done=[];successful=0
 try:
  gpu=lock_gpu();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;proto0=json.loads((NARROW/"protocol.json").read_text(encoding="utf8"));data=build_data();ze,thick,w,cuts,agg=z_geometry(data);days=np.asarray(data.days,dtype=str);ids=[int(np.flatnonzero(days==d)[0]) for d in proto0["dates"]];dev=torch.device("cuda");cache=Cache(data,ids,ze,dev);mf,trace,mmeta=mining_build(data.days,data.splits["train"]);mine_np=mf[ids].astype(np.float32);mining=torch.from_numpy(mine_np).to(dev)
  if cache.input_sha!=proto0["input_sha256"] or data.metadata["source_sha256"]!=proto0["source_sha256"] or hashlib.sha256(mine_np.tobytes()).hexdigest()!=proto0["mining_sha256"]:raise RuntimeError("frozen input/source/mining identity mismatch")
  check=label_check(data,ze,ids);atomic(OUT/"label_check.json",check)
  if not check["pass"]:raise RuntimeError("Gaussian label check failed")
  narrow=torch.load(NARROW/"diagnostic.pt",map_location="cpu");initial=narrow["states"][0];init_sha=state_hash(initial);means=data.counts.sum((2,3),dtype=np.float64)[np.asarray(data.splits["train"],int)].mean(0);protocol={"task_id":TASK,"groups":[x[0] for x in ALL],"new_groups":[x[0] for x in GROUPS],"dates":proto0["dates"],"source_sha256":proto0["source_sha256"],"input_sha256":proto0["input_sha256"],"mining_sha256":proto0["mining_sha256"],"initial_full_state_sha256":init_sha,"optimizer":"Adam lr=.001 clip5","updates_per_new_group":1000,"microbatch":3,"effective_batch":9,"precision":"FP32 AMP/TF32 off","gpu":gpu,"formal_B1_started":False};atomic(OUT/"protocol.json",protocol)
  results=[];models={};targets={};curves=[]
  # Read-only narrow evaluation.
  m=model_for(data,ze,thick,agg,means,dev);m.load_state_dict(narrow["states"][1000],strict=True);t=GaussianTargets(data,ze,2.5,1.25);basic,_,_=evaluate(m,cache,mining,t,data,ze,ids,1000);common=common_metrics(m,t,cache,mining,data,ze,ids);results.append({"group":"G_2p5_1p25","sigma_xy_m":2.5,"sigma_z_m":1.25,"reused":True,"basic":basic,"common":common});models["G_2p5_1p25"]=copy_state(m);targets["G_2p5_1p25"]=t
  for name,sx,sz in GROUPS:
   print("group_start",name,flush=True);seed();m=model_for(data,ze,thick,agg,means,dev);m.load_state_dict(initial,strict=True);t=GaussianTargets(data,ze,sx,sz);opt=torch.optim.Adam(m.parameters(),lr=.001);snap={0:copy_state(m)};metrics=[];a,_,_=evaluate(m,cache,mining,t,data,ze,ids,0);metrics.append(a)
   for step in range(1,1001):
    if time.perf_counter()-start>budget:raise TimeoutError("comparison execution budget exhausted")
    m.train();opt.zero_grad(set_to_none=True);cl=sl=0.
    for j in range(0,9,3):
     ii=ids[j:j+3];mu,lxy,lrz=m(*cache.batch(ii,mining));c,s,n=t.loss(mu,lxy,lrz,ii);lc=c[:,2:].sum()/9;ls=s[:,2:].sum()/9;loss=lc+ls
     if not torch.isfinite(loss):raise FloatingPointError(f"{name} nonfinite loss at {step}")
     loss.backward();cl+=float(lc);sl+=float(ls)
    pre=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5.))
    if not np.isfinite(pre):raise FloatingPointError(f"{name} nonfinite gradient at {step}")
    opt.step();successful+=1
    if step%200==0:curves.append({"group":name,"step":step,"count_loss":cl,"space_loss":sl,"total_loss":cl+sl,"preclip_grad_norm":pre,"elapsed_seconds":time.perf_counter()-start});write_csv(OUT/"training_curves.csv",curves);atomic(OUT/"progress.json",{"group":name,"step":step,"completed_groups":done,"successful_updates_total":successful,"formal_B1_started":False});print("train",name,step,flush=True)
    if step in (300,1000):x,_,_=evaluate(m,cache,mining,t,data,ze,ids,step);metrics.append(x);snap[step]=copy_state(m)
   base=metrics[0]["true_KL_CE_minus_H"]
   for x in metrics:x["relative_initial_KL_drop"]=None if base<=1e-12 else 1-x["true_KL_CE_minus_H"]/base
   common=common_metrics(m,t,cache,mining,data,ze,ids);r={"group":name,"sigma_xy_m":sx,"sigma_z_m":sz,"reused":False,"metrics":metrics,"basic":metrics[-1],"common":common};atomic(OUT/f"result_{name}.json",r);torch.save({"diagnostic_only":True,"task_id":TASK,"group":name,"states":snap,"optimizer":opt.state_dict(),"successful_updates":1000,"formal_B1_started":False},OUT/f"diagnostic_{name}.pt");results.append(r);models[name]=copy_state(m);targets[name]=t;done.append(name);print("group_end",name,flush=True)
  # Label evidence from the fixed Stage-A table.
  with (ROOT/"gaussian_reconstruction_basis/candidate_summary.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
  evidence=[r for r in rows if r["method"]=="G" and (float(r["sigma_xy_m"]),float(r["sigma_z_m"])) in {(x[1],x[2]) for x in ALL}];write_csv(OUT/"label_evidence.csv",evidence)
  comp=[]
  for r in results:
   b=r["basic"];c=r["common"]["CD"];comp.append({"group":r["group"],"sigma_xy_m":r["sigma_xy_m"],"sigma_z_m":r["sigma_z_m"],"reused":r["reused"],"count_mae_CD":b["count_mae_CD"],"count_relative_mae_CD":b["count_relative_mae_CD"],"own_label_KL":b["true_KL_CE_minus_H"],"actual_peak_f1":r["common"]["peak_f1"],"peak_tp":r["common"]["peak_tp"],"peak_fp":r["common"]["peak_fp"],"peak_fn":r["common"]["peak_fn"],"matched_distance_median_m":r["common"]["matched_distance_median_m"],**c})
  write_csv(OUT/"comparison.csv",comp)
  case=int(np.flatnonzero(days=="2020-04-15")[0]);events=[e for e in data.events[case] if e[0] in (2,3)];labels={};preds={}
  for name,sx,sz in ALL:
   m=model_for(data,ze,thick,agg,means,dev);m.load_state_dict(models[name],strict=True);q,p=projections(m,targets[name],cache,mining,data,ze,case);labels[name]=q;preds[name]=p
  try:plot_grid(labels,data,ze,events,OUT/"labels_2020-04-15.png","Five Gaussian labels; full-domain normalized, local display");plot_grid(preds,data,ze,events,OUT/"fits_2020-04-15.png","Five fitted intensities; nine-day training diagnostic")
  except Exception:atomic(OUT/"plot_error.json",{"traceback":traceback.format_exc()});raise
  best=min(comp,key=lambda x:x["raw_event_nll"]);narrow_row=comp[0];text=f"# 中间监督带宽九日诊断结论\n\n四个新增组均完成1000次更新；窄组只读复用。共同原始事件NLL最低为 {best['group']}（{best['raw_event_nll']:.4f}），但这只是九日训练内拟合证据，不是未来最优带宽。窄组原始事件NLL为 {narrow_row['raw_event_nll']:.4f}。比较必须同时查看 comparison.csv 的次数误差、峰TP/FP/FN/F1、匹配距离与10/20m球形邻域质量；各自标签KL不用于直接选赢家。标签保真证据来自194事件日/552事件的阶段A汇总，普通G不严格守层，较大sigmaZ跨层扩散更明显。建议仅将共同原始点指标与集中度不劣于窄组的候选带入后续验证；若无同时改善者，则本轮未找到明确优势带宽。正式B1未启动。\n";(OUT/"结论_中文.md").write_text(text,encoding="utf8")
  summary={"task_id":TASK,"status":"completed_and_stopped","new_groups_completed":done,"successful_updates_total":successful,"best_raw_event_nll_group":best["group"],"selection_basis":"common raw-event metrics plus count and concentration; not own-label KL","elapsed_seconds":time.perf_counter()-start,"formal_B1_started":False};atomic(OUT/"summary.json",summary);atomic(OUT/"progress.json",summary);return summary["status"]
 except Exception:
  atomic(OUT/"failure.json",{"task_id":TASK,"completed_groups":done,"successful_updates_total":successful,"traceback":traceback.format_exc(),"elapsed_seconds":time.perf_counter()-start,"formal_B1_started":False});raise