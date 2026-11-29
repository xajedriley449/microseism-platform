"""input_target_factorial_v1：GPU输入×监督交叉实验核心。"""
from __future__ import annotations
import copy,csv,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np,torch
from scipy.special import ndtr
from fouryear_data import count_history_features,prior_recent_rate,rolling_three_day_log_frames
from run_fouryear_threeview import rolling_views
from run_fouryear_xyz_projection import make_model,sequences,batch_events,loss_components
from run_fouryear_energy import seed_all
from input_xyz_bandwidth import XYZCache,z_views
from run_fouryear_kde_input import gaussian_count
from kde_borehole170 import layer_fractions,assign_layer

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/input_target_factorial_v1";SOURCE_SHA="5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108"
INPUTS={"I_RAW":(None,0),"I_5_0":(5,0),"I_10_0":(10,0),"I_20_0":(20,0),"I_40_0":(40,0),"I_80_0":(80,0),"I_40_2p5":(40,2.5),"I_40_10":(40,10)}
TARGETS={"R":None,"G_5_2p5":(5,2.5),"G_20_5":(20,5),"G_40_10":(40,10),"G_80_10":(80,10)}
CASES=("2022-08-12","2022-09-04","2022-05-15")

def atomic_json(path,obj):
 p=Path(path);t=Path(str(p)+".tmp");t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8");t.replace(p)
def write_csv(path,rows):
 rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r));t=Path(str(path)+".tmp")
 with t.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fields,restval="NA");w.writeheader();w.writerows(rows)
 t.replace(path)
def axis_mass(edges,x,s):
 a=np.diff(ndtr((np.asarray(edges,dtype=np.float64)-x)/s));return (a/a.sum()).astype(np.float32)
def state_hash(state):
 h=hashlib.sha256()
 for k,v in state.items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def initial_state(data,ze,agg,dev,seed):
 seed_all(seed);m=make_model(data,ze,agg,dev);return copy.deepcopy(m.state_dict()),state_hash(m.state_dict())

class InputCache:
 def __init__(self,data,xz,yz,w,dev,name):
  xy,z=INPUTS[name];raw=rolling_three_day_log_frames(data.counts).astype(np.float32)
  if xy is None:extra=raw
  else:
   extra=np.zeros_like(raw)
   for i in range(2,len(data.days)):extra[i]=np.log1p(gaussian_count(data.counts[i-2:i+1].sum(0,dtype=np.int32),data.areas,xy/5.)).astype(np.float32)
  xf,yf=z_views(data,xz,yz,w,z);self.device=dev;self.xy=torch.from_numpy(np.concatenate((raw,extra),1).astype(np.float16)).to(dev);self.xz=torch.from_numpy(xf).to(dev);self.yz=torch.from_numpy(yf).to(dev);self.target=torch.from_numpy(data.counts).to(dev)
  h=count_history_features(data.counts);base,_=prior_recent_rate(data.counts,data.splits["train"]);self.hist=torch.from_numpy(np.log1p(h).astype(np.float32)).to(dev);self.base=torch.from_numpy(base.astype(np.float32)).to(dev)

class Supervision:
 """事件索引与各监督轴质量一次预计算；训练时只做GPU批量收缩。"""
 def __init__(self,data,ze,dev):
  rows=[]
  for day,evs in enumerate(data.events):
   for e in evs:rows.append((day,e))
  self.day=torch.tensor([r[0] for r in rows],device=dev);self.g=torch.tensor([r[1][0] for r in rows],device=dev);self.iz=torch.tensor([r[1][1] for r in rows],device=dev);self.iy=torch.tensor([r[1][2] for r in rows],device=dev);self.ix=torch.tensor([r[1][3] for r in rows],device=dev);self.w=torch.tensor([r[1][4] for r in rows],device=dev,dtype=torch.float32)
  self.by_day=[torch.nonzero(self.day==i).flatten() for i in range(len(data.days))];self.axes={}
  xyz=[(r[1][6],r[1][7],r[1][8]) for r in rows]
  for name,bw in TARGETS.items():
   if bw is None:continue
   sx,sz=bw;px=np.stack([axis_mass(data.x_edges,q[0],sx) for q in xyz]);py=np.stack([axis_mass(data.y_edges,q[1],sx) for q in xyz]);pz=np.stack([axis_mass(ze,q[2],sz) for q in xyz]);self.axes[name]=(torch.from_numpy(px).to(dev),torch.from_numpy(py).to(dev),torch.from_numpy(pz).to(dev))
 def event_ids(self,ids):
  out=[];local=[]
  for b,i in enumerate(map(int,ids)):
   q=self.by_day[i];out.append(q);local.append(torch.full((len(q),),b,device=q.device,dtype=torch.long))
  return (torch.cat(out),torch.cat(local)) if out else (torch.empty(0,dtype=torch.long,device=self.day.device),torch.empty(0,dtype=torch.long,device=self.day.device))
 def loss(self,mu,lxy,lrz,ids,target,event_chunk=16):
  eid,b=self.event_ids(ids);g=self.g[eid];wt=self.w[eid];n=torch.zeros((len(ids),4),device=mu.device);n.index_put_((b,g),wt,accumulate=True);pos=torch.zeros_like(n)
  if target=="R":val=-(lxy[b,g,self.iy[eid],self.ix[eid]]+lrz[b,g,self.iz[eid],self.iy[eid],self.ix[eid]])*wt;pos.index_put_((b,g),val,accumulate=True)
  else:
   px,py,pz=self.axes[target]
   for s in range(0,len(eid),event_chunk):
    ee=eid[s:s+event_chunk];bb=b[s:s+event_chunk];gg=g[s:s+event_chunk];ww=wt[s:s+event_chunk];qx=px[ee];qy=py[ee];qz=pz[ee];xy=torch.einsum("ey,ex,eyx->e",qy,qx,lxy[bb,gg].float());xyz=torch.einsum("ez,ey,ex,ezyx->e",qz,qy,qx,lrz[bb,gg].float());pos.index_put_((bb,gg),-ww*(xy+xyz),accumulate=True)
  count=mu.float()-n*torch.log(mu.float().clamp_min(1e-12));return count,pos,n

def raw_validation(model,cache,sup,ids,micro):
 model.eval();tot=0.;cd=0.;days=0
 with torch.inference_mode():
  for s in range(0,len(ids),micro):
   ii=ids[s:s+micro];x,a,z,y,h,r=sequences(cache,ii)
   with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,a,z,h,r);c,p,n=sup.loss(mu,lxy,lrz,ii,"R")
   tot+=float((c+p).sum());cd+=float((c[:,2:]+p[:,2:]).sum());days+=len(ii)
 return {"joint_per_day":tot/days,"cd_joint_per_day":cd/days}

def protocol(data,micro,gpu):
 q={"task_id":"input_target_factorial_v1","source_sha256":data.metadata["source_sha256"],"inputs":INPUTS,"targets":TARGETS,"model":"StructuredXYZModel/direct_xyz/5092","loss":"sum_g(mu-Nlogmu-sum_v Qlogp), equal levels","screen":{"seed":42,"epochs":20,"cells":40},"final":{"seeds":[42,43,44],"max_epochs":50,"patience_from_epoch21":8,"max_configs":4},"selection":{"primary":"raw-event C+D joint/day","near_tolerance":"0.01*max(abs(min),1e-8)","tie":"ball20 high, V50 low, fixed id"},"optimizer":{"Adam_lr":.001,"effective_batch":32,"microbatch":micro,"AMP":True,"clip":5},"gpu":gpu,"evaluation":"2022 only; common raw events; GPU spatial sort","pending":["Z absolute datum","monitoring completeness","unknown geology"]};q["protocol_sha256"]=hashlib.sha256(json.dumps(q,sort_keys=True,default=str).encode()).hexdigest();return q

def train(data,ze,agg,records,cache,sup,input_name,target,seed,micro,max_epochs,path,init_state,init_hash,resume_from=None):
 spec={"input":input_name,"target":target,"seed":seed,"max_epochs":max_epochs,"micro":micro,"source":data.metadata["source_sha256"],"initial_hash":init_hash};m=make_model(data,ze,agg,cache.device);m.load_state_dict(init_state);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler(True);start=0;stale=0;best=np.inf;best_epoch=0;best_state=copy.deepcopy(m.state_dict());history=[];updates=skips=0
 last=Path(str(path)+".last.pt");source=resume_from if resume_from and Path(resume_from).exists() else last
 if source.exists():
  q=torch.load(source,map_location=cache.device,weights_only=False);base={k:v for k,v in q["spec"].items() if k!="max_epochs"};cur={k:v for k,v in spec.items() if k!="max_epochs"}
  if base!=cur:raise RuntimeError(f"resume协议不匹配 {source}")
  m.load_state_dict(q["model"]);opt.load_state_dict(q["optimizer"]);sc.load_state_dict(q["scaler"]);start=q["epoch"];stale=q["stale"];best=q["best"];best_epoch=q["best_epoch"];best_state=q["best_state"];history=q["history"];updates=q["updates"];skips=q["skips"];random.setstate(q["rng_python"]);np.random.set_state(q["rng_numpy"]);torch.set_rng_state(q["rng_cpu"].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in q["rng_cuda"]])
 t=time.perf_counter();train_ids=np.asarray([i for i in data.splits["train"] if i>=9]);val=data.splits["validation"]
 for ep in range(start+1,max_epochs+1):
  et=time.perf_counter();m.train();order=train_ids[np.random.default_rng(seed+ep).permutation(len(train_ids))];seen=0
  for q0 in range(0,len(order),32):
   chunk=order[q0:q0+32];opt.zero_grad(set_to_none=True)
   for j in range(0,len(chunk),micro):
    ii=chunk[j:j+micro];x,a,z,y,h,r=sequences(cache,ii)
    with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r);c,p,n=sup.loss(mu,lxy,lrz,ii,target);loss=(c+p).sum()/len(chunk)
    sc.scale(loss).backward();seen+=len(ii)
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);oldscale=sc.get_scale();sc.step(opt);sc.update();skips+=int(sc.get_scale()<oldscale);updates+=int(sc.get_scale()>=oldscale)
  va=raw_validation(m,cache,sup,val,micro);score=va["joint_per_day"];history.append({"epoch":ep,**va,"epoch_seconds":time.perf_counter()-et,"samples_per_second":seen/(time.perf_counter()-et)})
  if score<best-1e-7:best=score;best_epoch=ep;best_state=copy.deepcopy(m.state_dict());stale=0
  elif ep>=20:stale+=1
  payload={"complete":True,"spec":spec,"epoch":ep,"model":m.state_dict(),"optimizer":opt.state_dict(),"scaler":sc.state_dict(),"stale":stale,"best":best,"best_epoch":best_epoch,"best_state":best_state,"history":history,"updates":updates,"skips":skips,"rng_python":random.getstate(),"rng_numpy":np.random.get_state(),"rng_cpu":torch.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state_all()};tmp=Path(str(last)+".tmp");torch.save(payload,tmp);tmp.replace(last);print(f"progress cell={input_name}×{target} seed={seed} epoch={ep}/{max_epochs} joint={score:.6f} updates={updates} sec={time.perf_counter()-t:.1f}",flush=True)
  if max_epochs>20 and ep>=20 and stale>=8:break
 m.load_state_dict(best_state);done={"complete":True,"spec":spec,"state_dict":m.state_dict(),"best_epoch":best_epoch,"last_epoch":history[-1]["epoch"],"history":history,"updates":updates,"skips":skips,"elapsed_seconds":time.perf_counter()-t};tmp=Path(str(path)+".tmp");torch.save(done,tmp);tmp.replace(path);return m,done

def detailed_eval(data,ze,volume,layers,model,cache,sup,micro,candidate,seed,case_ids):
 """365日单次forward；空间排序、球质量与层投影均留在GPU。"""
 model.eval();dev=cache.device;vol=torch.as_tensor(volume,device=dev,dtype=torch.float32);frac=torch.as_tensor(layer_fractions(ze,layers),device=dev,dtype=torch.float32);zc=torch.as_tensor((ze[:-1]+ze[1:])/2,device=dev);yc=torch.as_tensor((data.y_edges[:-1]+data.y_edges[1:])/2,device=dev);xc=torch.as_tensor((data.x_edges[:-1]+data.x_edges[1:])/2,device=dev);totvol=vol.sum();acc={k:0. for k in ("joint","count","position","mae","mu","n","xyz","xy","zxy","cov1","cov2p5","cov5","cov10","ball10","ball20","v50","cal50","cal80","cal90","tv","brier")};ne=0;cases={};daily=[];t=time.perf_counter()
 with torch.inference_mode():
  for i in map(int,data.splits["validation"]):
   x,a,z,y,h,r=sequences(cache,[i])
   with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,a,z,h,r)
   c,praw,n4=sup.loss(mu,lxy,lrz,[i],"R");rate=mu[0,2:4].sum().float();n=float(n4[0,2:].sum());lp3=torch.logsumexp(torch.stack((torch.log(mu[0,2].float().clamp_min(1e-12))+lxy[0,2,:, :].float()[None]+lrz[0,2].float(),torch.log(mu[0,3].float().clamp_min(1e-12))+lxy[0,3,:,:].float()[None]+lrz[0,3].float())),0)-torch.log(rate.clamp_min(1e-12));q=lp3.exp();count=float(rate-n*torch.log(rate.clamp_min(1e-12))+torch.lgamma(torch.tensor(n+1,device=dev)));pos=0.
   ev=[e for e in data.events[i] if e[0] in (2,3)]
   for e in ev:pos-=e[4]*float(lp3[e[1],e[2],e[3]])
   acc["count"]+=count;acc["position"]+=pos;acc["joint"]+=count+pos;acc["mae"]+=abs(float(rate)-n);acc["mu"]+=float(rate);acc["n"]+=n;acc["brier"]+=(float(1-torch.exp(-rate))-float(n>0))**2;row={"candidate":candidate,"seed":seed,"date":str(data.days[i]),"N_CD":n,"mu_CD":float(rate),"joint_CD":count+pos}
   if n:
    ne+=int(n);dens=(q/vol).flatten();order=torch.argsort(dens,descending=True,stable=True);cumv=torch.cumsum(vol.flatten()[order],0);cump=torch.cumsum(q.flatten()[order],0)
    truth=torch.tensor([e[1]*q.shape[1]*q.shape[2]+e[2]*q.shape[2]+e[3] for e in ev],device=dev);inv=torch.empty_like(order);inv[order]=torch.arange(len(order),device=dev);ranks=inv[truth]
    for pct,key in ((.01,"cov1"),(.025,"cov2p5"),(.05,"cov5"),(.1,"cov10")):acc[key]+=sum(e[4] for e,rr in zip(ev,ranks) if float(cumv[rr]/totvol)<=pct)
    for mass,key in ((.5,"cal50"),(.8,"cal80"),(.9,"cal90")):acc[key]+=sum(e[4] for e,rr in zip(ev,ranks) if float(cump[rr])<=mass)
    acc["v50"]+=n*float(cumv[torch.searchsorted(cump,torch.tensor(.5,device=dev))]/totvol)
    for rad,key in ((10,"ball10"),(20,"ball20")):
     mask=torch.zeros_like(q,dtype=torch.bool)
     for e in ev:mask|=(zc[:,None,None]-e[8])**2+(yc[None,:,None]-e[7])**2+(xc[None,None,:]-e[6])**2<=rad**2
     acc[key]+=n*float(q[mask].sum())
    truthlay=torch.zeros(len(layers),device=dev)
    for e in ev:truthlay[assign_layer(e[8],layers)]+=e[4]
    predlay=frac@q.sum((1,2));acc["tv"]+=n*.5*float(torch.abs(truthlay/n-predlay/predlay.sum()).sum());acc["xyz"]+=pos
   if i in case_ids:cases[str(data.days[i])]={"xy":(rate*q).sum(0).cpu().numpy(),"xz":(rate*q).sum(1).cpu().numpy(),"yz":(rate*q).sum(2).cpu().numpy()}
   daily.append(row)
   if (i-int(data.splits["validation"][0])+1)%50==0:print("eval_progress",candidate,seed,i-int(data.splits["validation"][0])+1,"/365",flush=True)
 d=365;out={"candidate":candidate,"seed":seed,"cd_joint_per_day":acc["joint"]/d,"cd_count_nll_per_day":acc["count"]/d,"cd_position_nll_per_event":acc["position"]/max(ne,1),"cd_mae":acc["mae"]/d,"mu_sum":acc["mu"],"N_sum":acc["n"],"brier":acc["brier"]/d,"xyz_nll":acc["xyz"]/max(ne,1),"coverage1":acc["cov1"]/max(ne,1),"coverage2p5":acc["cov2p5"]/max(ne,1),"coverage5":acc["cov5"]/max(ne,1),"coverage10":acc["cov10"]/max(ne,1),"ball10":acc["ball10"]/max(ne,1),"ball20":acc["ball20"]/max(ne,1),"v50":acc["v50"]/max(ne,1),"calibration50":acc["cal50"]/max(ne,1),"calibration80":acc["cal80"]/max(ne,1),"calibration90":acc["cal90"]/max(ne,1),"layer_tv":acc["tv"]/max(ne,1),"cd_events":ne,"evaluation_seconds":time.perf_counter()-t};return out,daily,cases