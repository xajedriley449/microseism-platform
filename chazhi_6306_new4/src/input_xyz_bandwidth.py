"""input_xyz_bandwidth_v2的独立输入、训练状态、流式指标与折中排名。"""
from __future__ import annotations
import copy,csv,hashlib,json,time
from pathlib import Path
import numpy as np,torch
from scipy.special import ndtr
from fouryear_data import count_history_features,prior_recent_rate,rolling_three_day_log_frames
from run_fouryear_threeview import rolling_views
from run_fouryear_xyz_projection import make_model,sequences,batch_events,loss_components,objective,component_terms,shuffled_ids,dense_prob
from run_fouryear_energy import seed_all,full_poisson_nll
from run_fouryear_kde_input import gaussian_count
from kde_borehole170 import assign_layer,layer_fractions

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/input_xyz_bandwidth_v2"
XY=(5,10,20,40,80);Z=(0,2.5,5,10,20);KXY=(0,5,10,20,40,80)
DISPLAY_DATES=("2022-08-12","2022-09-04","2022-08-06","2022-05-15")

def atomic_json(path,obj):
 p=Path(path);t=Path(str(p)+".tmp");t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8");t.replace(p)
def write_csv(path,rows):
 rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r));t=Path(str(path)+".tmp")
 with t.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fields,restval="NA");w.writeheader();w.writerows(rows)
 t.replace(path)
def config_id(xy,z):return f"xy{xy:g}_z{z:g}".replace(".","p")

def z_transfer(edges,sigma):
 n=len(edges)-1
 if sigma==0:return np.eye(n)
 c=(np.asarray(edges[:-1])+np.asarray(edges[1:]))/2;lo=(np.asarray(edges[:-1])[:,None]-c[None])/sigma;hi=(np.asarray(edges[1:])[:,None]-c[None])/sigma
 k=np.where(lo>=0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo));return k/k.sum(0,keepdims=True)

def z_views(data,xz,yz,w,sigma):
 if sigma==0:
  _,a,b=rolling_views(data,xz,yz,w,False);return a,b
 k=z_transfer(data.z_edges,sigma);a=np.zeros_like(xz,dtype=np.float16);b=np.zeros_like(yz,dtype=np.float16)
 for i in range(2,len(data.days)):
  sx=xz[i-2:i+1].sum(0,dtype=np.int32);sy=yz[i-2:i+1].sum(0,dtype=np.int32)
  a[i]=np.log1p(np.einsum("kj,gjx->gkx",k,sx,optimize=True)).astype(np.float16);b[i]=np.log1p(np.einsum("kj,gjy->gky",k,sy,optimize=True)).astype(np.float16)
 return a,b

class XYZCache:
 def __init__(self,data,xz,yz,w,dev,xy,z):
  raw=rolling_three_day_log_frames(data.counts).astype(np.float32);extra=np.zeros_like(raw)
  for i in range(2,len(data.days)):
   c=data.counts[i-2:i+1].sum(0,dtype=np.int32);extra[i]=np.log1p(gaussian_count(c,data.areas,xy/5.)).astype(np.float32)
  xf,yf=z_views(data,xz,yz,w,z);dt=torch.float16 if dev.type=="cuda" else torch.float32
  self.xy=torch.from_numpy(np.concatenate((raw,extra),1).astype(np.float16)).to(dev,dtype=dt);self.xz=torch.from_numpy(xf).to(dev,dtype=dt);self.yz=torch.from_numpy(yf).to(dev,dtype=dt)
  self.target=torch.from_numpy(data.counts).to(dev);h=count_history_features(data.counts);base,_=prior_recent_rate(data.counts,data.splits["train"]);self.hist=torch.from_numpy(np.log1p(h).astype(np.float32)).to(dev);self.base=torch.from_numpy(base.astype(np.float32)).to(dev);self.device=dev

def protocol(data,xy,z,seed,budget):
 q={"task_id":"input_xyz_bandwidth_v2","source_sha256":data.metadata["source_sha256"],"grid_sha256":hashlib.sha256(np.r_[data.x_edges,data.y_edges,data.z_edges].tobytes()).hexdigest(),"model":"StructuredXYZModel/direct_xyz","supervision":"raw_four_level_count_and_event_xyz","sigma_input_xy_m":xy,"sigma_input_z_m":z,"z_semantics":"finite-domain integrated Gaussian column transfer on rolling raw XZ/YZ counts; Z0 exact old rolling_views","xy_semantics":"old gaussian_count extra channels with old 1pct area background","training":{"max_epochs":budget,"patience":8,"Adam_lr":.001,"effective_batch":32,"microbatch":4,"clip":5,"AMP":True},"seed":seed};q["sha256"]=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest();return q

def train_resumable(data,cache,records,ze,agg,xy,z,seed,max_epochs,path):
 """best与last分存；seed42可从10轮last真实接续到50轮。"""
 spec=protocol(data,xy,z,seed,max_epochs);m=make_model(data,ze,agg,cache.device);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler(enabled=cache.device.type=="cuda");start=0;stale=0;hist=[];best_score=np.inf;best_epoch=0;best_state=None;updates=0
 last=Path(str(path)+".last.pt")
 if last.exists():
  q=torch.load(last,map_location=cache.device,weights_only=False);base={k:v for k,v in q["protocol"].items() if k not in ("training","sha256")};cur={k:v for k,v in spec.items() if k not in ("training","sha256")}
  if q.get("complete") and base==cur and q["epoch"]<max_epochs:m.load_state_dict(q["model"]);opt.load_state_dict(q["optimizer"]);sc.load_state_dict(q["scaler"]);start=q["epoch"];stale=q["stale"];hist=q["history"];best_score=q["best_score"];best_epoch=q["best_epoch"];best_state=q["best_state"];updates=q["updates"];torch.set_rng_state(q["torch_rng"].cpu());np.random.set_state(q["numpy_rng"])
 if not hist:
  seed_all(seed);v=component_terms(m,cache,records,data.splits["validation"],4);best_score=float((v["count"]+v["xyz"]).sum());best_state=copy.deepcopy(m.state_dict());hist=[{"epoch":0,"validation_common_joint":best_score}]
 t=time.perf_counter()
 for ep in range(start+1,max_epochs+1):
  m.train();order=shuffled_ids(data.splits["train"],cache.device,seed+ep)
  for q0 in range(0,len(order),32):
   chunk=order[q0:q0+32];opt.zero_grad(set_to_none=True)
   for j in range(0,len(chunk),4):
    ii=chunk[j:j+4];x,a,zv,y,h,r=sequences(cache,ii)
    with torch.cuda.amp.autocast(enabled=cache.device.type=="cuda"):mu,lxy,lrz=m(x,a,zv,h,r);parts=loss_components(mu,lxy,lrz,y,batch_events(records,ii,cache.device));loss=objective(parts,"direct_xyz").sum()/len(chunk)
    sc.scale(loss).backward()
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update();updates+=1
  v=component_terms(m,cache,records,data.splits["validation"],4);score=float((v["count"]+v["xyz"]).sum());hist.append({"epoch":ep,"validation_common_joint":score});
  if score<best_score-1e-7:best_score=score;best_epoch=ep;best_state=copy.deepcopy(m.state_dict());stale=0
  else:stale+=1
  payload={"complete":True,"protocol":spec,"epoch":ep,"stale":stale,"history":hist,"best_score":best_score,"best_epoch":best_epoch,"best_state":best_state,"model":m.state_dict(),"optimizer":opt.state_dict(),"scaler":sc.state_dict(),"updates":updates,"torch_rng":torch.get_rng_state(),"numpy_rng":np.random.get_state()};tmp=Path(str(last)+".tmp");torch.save(payload,tmp);tmp.replace(last);print("train",config_id(xy,z),seed,"epoch",ep,"joint",score,flush=True)
  if stale>=8:break
 m.load_state_dict(best_state);final={"complete":True,"protocol":spec,"state_dict":m.state_dict(),"history":hist,"selected_epoch":best_epoch,"last_epoch":hist[-1]["epoch"],"stale":stale,"updates":updates,"elapsed_seconds":time.perf_counter()-t};tmp=Path(str(path)+".tmp");torch.save(final,tmp);tmp.replace(path);return m,final

def load_v2(path,data,xy,z,seed,max_epochs,dev,ze,agg):
 q=torch.load(path,map_location=dev,weights_only=False);expected=protocol(data,xy,z,seed,max_epochs)
 if not q.get("complete") or q["protocol"]!=expected:raise RuntimeError(f"v2 checkpoint协议不匹配: {path}")
 m=make_model(data,ze,agg,dev);m.load_state_dict(q["state_dict"]);return m,q

def rank_rows(rows,metrics=("xyz_nll","daily_mae","coverage5","ball20","v50","layer_tv")):
 n=len(rows);directions={"coverage5":-1,"ball20":-1};rankcols=[]
 for key in metrics:
  vals=np.array([float(r[key])*directions.get(key,1) for r in rows]);order=np.argsort(vals,kind="stable");ranks=np.empty(n,float);p=0
  while p<n:
   q=p+1
   while q<n and vals[order[q]]==vals[order[p]]:q+=1
   ranks[order[p:q]]=(p+q-1)/2;p=q
  ranks=ranks/(n-1) if n>1 else np.zeros(n);rankcols.append(ranks)
 for i,r in enumerate(rows):r["accuracy_rank"]=float(np.mean([rankcols[j][i] for j in (0,1,2)]));r["fidelity_rank"]=float(np.mean([rankcols[j][i] for j in (3,4,5)]));r["compromise_score"]=.5*(r["accuracy_rank"]+r["fidelity_rank"]);r["accuracy_priority_score"]=.75*r["accuracy_rank"]+.25*r["fidelity_rank"];r["fidelity_priority_score"]=.25*r["accuracy_rank"]+.75*r["fidelity_rank"]
 return rows

def fast_metrics(data,records,ze,volume,layers,generator,candidate,seed,case_ids=()):
 frac=layer_fractions(ze,layers);zc=(ze[:-1]+ze[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;xc=(data.x_edges[:-1]+data.x_edges[1:])/2;acc={"days":0,"mae":0.,"xyz":0.,"events":0,"cov5":0.,"cov10":0.,"b10":0.,"b20":0.,"v50":0.,"tv":0.};cases={}
 for i,mu,p4 in generator:
  rate=float(mu[2]+mu[3]);q=(mu[2]*p4[2]+mu[3]*p4[3])/rate if rate>0 else (p4[2]+p4[3])/2;q=q/q.sum();ev=[e for e in data.events[i] if e[0] in (2,3)];n=sum(e[4] for e in ev);acc["days"]+=1;acc["mae"]+=abs(n-rate)
  if n:
   for e in ev:acc["xyz"]-=e[4]*np.log(max(q[e[1],e[2],e[3]],1e-300))
   ids=np.argsort(-(q/volume).ravel(),kind="stable");cumv=np.cumsum(volume.ravel()[ids]);total=volume.sum();truth=np.zeros(q.shape,bool)
   for e in ev:truth[e[1],e[2],e[3]]=True
   for pct,key in ((.05,"cov5"),(.10,"cov10")):
    take=ids[:np.searchsorted(cumv,pct*total)+1];mask=np.zeros(q.size,bool);mask[take]=1;mask=mask.reshape(q.shape);acc[key]+=sum(e[4] for e in ev if mask[e[1],e[2],e[3]])
   cp=np.cumsum(q.ravel()[ids]);acc["v50"]+=n*float(cumv[np.searchsorted(cp,.5)]/total)
   for rad,key in ((10,"b10"),(20,"b20")):
    mask=np.zeros(q.shape,bool)
    for e in ev:mask|=(zc[:,None,None]-e[8])**2+(yc[None,:,None]-e[7])**2+(xc[None,None,:]-e[6])**2<=rad**2
    acc[key]+=n*float(q[mask].sum())
   truthlay=np.zeros(len(layers));
   for e in ev:truthlay[assign_layer(e[8],layers)]+=e[4]
   predlay=frac@q.sum((1,2));acc["tv"]+=n*.5*np.abs(truthlay/n-predlay/predlay.sum()).sum();acc["events"]+=n
  if i in case_ids:cases[str(data.days[i])]={"xy":(rate*q).sum(0),"xz":(rate*q).sum(1),"yz":(rate*q).sum(2)}
 a=acc;ne=max(1,a["events"]);return {"candidate":candidate,"seed":seed,"xyz_nll":a["xyz"]/ne,"daily_mae":a["mae"]/a["days"],"coverage5":a["cov5"]/ne,"coverage10":a["cov10"]/ne,"ball10":a["b10"]/ne,"ball20":a["b20"]/ne,"v50":a["v50"]/ne,"layer_tv":a["tv"]/ne,"validation_cd_events":a["events"]},cases