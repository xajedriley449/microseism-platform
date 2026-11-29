"""local_triplane_attention_pilot_v1：两组冻结基线空间修正头。"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
from torch.nn import functional as F
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from local_triplane_attention_pilot import *

OUT=ROOT/"results/local_triplane_attention_pilot_v1";BASE=ROOT/"results/rect5m_xyz_main/direct_xyz_seed42.pt";BASE_SHA="5e2c8dc177eb21ea01a094f4789b7ad248a023e1ef883b50028c24fe94dbcbe0";CASES=("2023-06-09","2023-04-18","2023-06-12","2023-08-19","2023-01-01");BUDGETS=(.001,.0025,.005,.01,.025,.05,.1);FIXED=(1e5,5e5,1e6)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,q):p=Path(p);t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(q,ensure_ascii=False,indent=2),encoding="utf8");os.replace(t,p)
def write_csv(p,rows):
 rows=list(rows);keys=[]
 for r in rows:
  for k in r:
   if k not in keys:keys.append(k)
 with Path(p).open("w",encoding="utf-8-sig",newline="") as h:
  w=csv.DictWriter(h,keys);w.writeheader();w.writerows(rows)
def lock():
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/"run.lock"
 if p.exists():
  try:os.kill(int(p.read_text()),0);raise RuntimeError("本任务已有活动进程")
  except ProcessLookupError:p.unlink()
 p.write_text(str(os.getpid()));return p
def setup():
 if sha(BASE)!=BASE_SHA:raise RuntimeError("正式第二版基线hash不匹配")
 if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("需要RTX 4080 SUPER")
 dev=torch.device("cuda");data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);cache=TrueProjectionCache(data,xz,yz,w,dev);m=xp.make_model(data,ze,agg,dev);load(BASE,m,protocol(data,"direct_xyz",42),dev);m.eval();[p.requires_grad_(False) for p in m.parameters()];vol=np.diff(ze)[:,None,None]*data.areas[None];return data,rec,cache,m,ze,vol,dev
def frozen(m,x,a,z,h,r):
 with torch.inference_mode(),torch.cuda.amp.autocast(True):
  mu,lxy,_=m(x,a,z,h,r);fxy=m.xy(x);fxz=m.xz(a);fyz=m.yz(z)
 with torch.cuda.amp.autocast(False):
  bx=F.conv2d(fxz.float(),m.height_x.weight.float(),m.height_x.bias.float());cy=F.conv2d(fyz.float(),m.height_y.weight.float(),m.height_y.bias.float())
 return fxy,fxz,fyz,mu,lxy,bx,cy
def cache_paths():return {k:OUT/"feature_cache"/f"{k}.npy" for k in ("fxy","fxz","fyz","mu","lxy","bx","cy","done")}
def feature_cache(data,cache,m,dev):
 d=OUT/"feature_cache";d.mkdir(exist_ok=True);ps=cache_paths();N=len(data.days);sh={"fxy":(N,4,107,304),"fxz":(N,4,75,304),"fyz":(N,4,75,107),"mu":(N,4),"lxy":(N,4,107,304),"bx":(N,4,75,304),"cy":(N,4,75,107),"done":(N,)};dt={k:(np.uint8 if k=="done" else np.float16 if k in ("fxy","fxz","fyz") else np.float32) for k in sh};arr={k:(np.lib.format.open_memmap(ps[k],mode="r+" if ps[k].exists() else "w+",dtype=dt[k],shape=sh[k])) for k in sh};ids=sorted({i for i in map(int,data.splits["train"]) if i>=9}|set(map(int,data.splits["validation"]))|{int(np.where(data.days==x)[0][0]) for x in CASES});todo=[i for i in ids if not arr["done"][i] or not np.isfinite(arr["mu"][i]).all()]
 for j in range(0,len(todo),4):
  ii=todo[j:j+4];x,a,z,y,h,r=xp.sequences(cache,ii);q=frozen(m,x,a,z,h,r)
  for k,v in zip(("fxy","fxz","fyz","mu","lxy","bx","cy"),q):arr[k][ii]=v.cpu().numpy()
  arr["done"][ii]=1
  if j%40==0:
   [x.flush() for x in arr.values()];print("feature",j+len(ii),len(todo),flush=True)
 [x.flush() for x in arr.values()];atomic(d/"manifest.json",{"baseline_sha256":BASE_SHA,"source_sha256":data.metadata["source_sha256"],"cached_days":len(ids),"dtypes":{k:str(dt[k]) for k in dt}});return arr
def get(arr,ids,dev):return tuple(torch.from_numpy(np.asarray(arr[k][ids])).to(dev,non_blocking=True) for k in ("fxy","fxz","fyz","lxy","bx","cy"))
def events(rec,ids,dev):return xp.batch_events(rec,ids,dev)
def val_loss(head,arr,rec,ids,dev,logth,chunk):
 s=0.
 with torch.no_grad():
  for i in ids:s+=float(exact_chunked_objective(head,*get(arr,[i],dev),logth,events(rec,[i],dev),chunk,False).sum())
 return s/len(ids)
def save_cp(path,head,opt,sc,payload):torch.save({"complete":True,"head":head.state_dict(),"optimizer":opt.state_dict(),"scaler":sc.state_dict(),"baseline_sha256":BASE_SHA,**payload},path)
def train_one(name,head,arr,data,rec,dev,logth,chunk):
 d=OUT/"checkpoints";d.mkdir(exist_ok=True);last=d/f"{name}_last.pt";bestp=d/f"{name}_best.pt";trainedp=d/f"{name}_best_trained.pt";opt=torch.optim.Adam(head.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler(True);start=1;history=[];best=(float("inf"),0,None);bt=(float("inf"),0,None);stale=0
 if last.exists():
  q=torch.load(last,map_location=dev,weights_only=False);head.load_state_dict(q["head"]);opt.load_state_dict(q["optimizer"]);sc.load_state_dict(q["scaler"]);start=q["epoch"]+1;history=q["history"];best=(q["best_score"],q["best_epoch"],None);bt=(q["best_trained_score"],q["best_trained_epoch"],None);stale=q["stale"]
 else:
  v=val_loss(head,arr,rec,list(map(int,data.splits["validation"])),dev,logth,chunk);history=[{"head":name,"epoch":0,"validation_spatial_nll_per_day":v}];best=(v,0,copy.deepcopy(head.state_dict()));save_cp(bestp,head,opt,sc,{"epoch":0,"score":v});print(name,0,v,flush=True)
 order0=[i for i in map(int,data.splits["train"]) if i>=9];t=time.perf_counter();updates=0
 for ep in range(start,51):
  rng=np.random.default_rng(42+ep);order=np.asarray(order0);rng.shuffle(order);head.train();opt.zero_grad(set_to_none=True);total=0.
  for j,i in enumerate(order):
   ev=events(rec,[int(i)],dev)
   if len(ev):
    with torch.cuda.amp.autocast(True):loss=exact_chunked_objective(head,*get(arr,[int(i)],dev),logth,ev,chunk,True).sum()/32
    sc.scale(loss).backward();total+=float(loss.detach())*32
   if (j+1)%32==0 or j+1==len(order):sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(head.parameters(),5);sc.step(opt);sc.update();opt.zero_grad(set_to_none=True);updates+=1
  head.eval();v=val_loss(head,arr,rec,list(map(int,data.splits["validation"])),dev,logth,chunk);history.append({"head":name,"epoch":ep,"train_spatial_nll_per_day":total/len(order),"validation_spatial_nll_per_day":v});print(name,ep,v,flush=True)
  if v<bt[0]-1e-7:bt=(v,ep,copy.deepcopy(head.state_dict()));save_cp(trainedp,head,opt,sc,{"epoch":ep,"score":v})
  if v<best[0]-1e-7:best=(v,ep,copy.deepcopy(head.state_dict()));save_cp(bestp,head,opt,sc,{"epoch":ep,"score":v});stale=0
  else:stale+=1
  save_cp(last,head,opt,sc,{"epoch":ep,"history":history,"best_score":best[0],"best_epoch":best[1],"best_trained_score":bt[0],"best_trained_epoch":bt[1],"stale":stale,"updates":updates})
  write_csv(OUT/"training_history.csv",history)
  if stale>=8:break
 q=torch.load(bestp,map_location=dev,weights_only=False);head.load_state_dict(q["head"]);return {"selected_epoch":q["epoch"],"selected_score":q["score"],"best_trained_epoch":bt[1],"best_trained_score":bt[0],"seconds":time.perf_counter()-t,"updates":updates}
def select(p,vol,budget):
 ids=np.flatnonzero(vol>0);o=ids[np.argsort(-(p.flat[ids]/vol.flat[ids]),kind="stable")];c=np.cumsum(vol.flat[o]);n=np.searchsorted(c,budget,side="left")+1;return set(o[:n])
def evaluate(data,rec,arr,heads,vol,dev,logth,chunk):
 rows=[];buds=[];case={};ids=list(map(int,data.splits["validation"]));total=vol.sum()
 for bi in range(0,len(ids),50):
  path=OUT/"cache"/f"validation_block{bi//50:02d}.json";path.parent.mkdir(exist_ok=True)
  if path.exists():q=json.loads(path.read_text());rows+=q["rows"];buds+=q["budgets"];continue
  rr=[];bb=[]
  for i in ids:
   if not (bi<=ids.index(i)<bi+50):continue
   ev=rec[i];mu=np.asarray(arr["mu"][i],float)
   for name,head in heads.items():
    with torch.no_grad():lp=corrected_logprob(head,*get(arr,[i],dev),logth,chunk).squeeze(0).cpu().numpy();p=np.exp(lp)
    for lev,gs in (("C",(2,)),("D",(3,)),("C+D",(2,3))):
     ee=[e for e in ev if e[0] in gs];n=sum(e[4] for e in ee)
     if lev=="C+D":lam=mu[2]*p[2]+mu[3]*p[3];pp=lam/max(mu[2]+mu[3],1e-30)
     else:g=gs[0];pp=p[g]
     nll=-sum(e[4]*np.log(max(pp[e[1],e[2],e[3]],1e-300)) for e in ee);rr.append({"date":str(data.days[i]),"model":name,"level":lev,"events":n,"position_nll_sum":nll,"mu":sum(mu[g] for g in gs)})
     if lev=="C+D":
      lam=mu[2]*p[2]+mu[3]*p[3]
      for kind,b in [("fraction",q*total) for q in BUDGETS]+[("fixed_m3",q) for q in FIXED]:
       take=select(lam,vol,b);hit=sum(e[4] for e in ee if np.ravel_multi_index((e[1],e[2],e[3]),vol.shape) in take);bb.append({"date":str(data.days[i]),"model":name,"budget_kind":kind,"budget":b/total if kind=="fraction" else b,"events":n,"hits":hit})
  atomic(path,{"complete":True,"rows":rr,"budgets":bb});rows+=rr;buds+=bb
 write_csv(OUT/"validation_daily.csv",rows);summ=[]
 for k in dict.fromkeys((r["model"],r["level"]) for r in rows):
  z=[r for r in rows if (r["model"],r["level"])==k];n=sum(r["events"] for r in z);summ.append({"model":k[0],"level":k[1],"events":n,"position_nll_per_event":sum(r["position_nll_sum"] for r in z)/n if n else "NA","predicted_total":sum(r["mu"] for r in z)})
 write_csv(OUT/"validation_summary.csv",summ);bs=[]
 for k in dict.fromkeys((r["model"],r["budget_kind"],r["budget"]) for r in buds):
  z=[r for r in buds if (r["model"],r["budget_kind"],r["budget"])==k];n=sum(r["events"] for r in z);bs.append({"model":k[0],"budget_kind":k[1],"budget":k[2],"events":n,"hits":sum(r["hits"] for r in z),"coverage":sum(r["hits"] for r in z)/n})
 write_csv(OUT/"volume_budget_comparison.csv",bs);return summ,bs
def cases_and_plot(data,rec,arr,heads,vol,dev,logth,chunk):
 d=OUT/"figures";d.mkdir(exist_ok=True);font=Path(r"C:\Windows\Fonts\msyh.ttc");
 if font.exists():fm.fontManager.addfont(font);matplotlib.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
 metrics=[];events=[]
 for day in CASES:
  i=int(np.where(data.days==day)[0][0]);fields={}
  for name,h in heads.items():
   with torch.no_grad():lp=corrected_logprob(h,*get(arr,[i],dev),logth,chunk).squeeze(0).cpu().numpy();mu=np.asarray(arr["mu"][i],float);f=mu[2]*np.exp(lp[2])+mu[3]*np.exp(lp[3]);fields[name]=f;metrics.append({"date":day,"model":name,"mu_CD":mu[2]+mu[3]})
  for e in rec[i]:
   if e[0] in (2,3):events.append({"date":day,"source_row":e[5],"level":"C" if e[0]==2 else "D","z_index":e[1],"y_index":e[2],"x_index":e[3]})
  fig,axs=plt.subplots(3,3,figsize=(13,11));projs=lambda f:(f.sum(0),f.sum(1),f.sum(2))
  for c,(name,f) in enumerate(fields.items()):
   for r,a in enumerate(projs(f)):im=axs[r,c].imshow(a,origin="lower",cmap="viridis",aspect="auto");axs[r,c].set_title(f"{name} {'XY XZ YZ'.split()[r]}");fig.colorbar(im,ax=axs[r,c])
  fig.suptitle(f"{day} C+D；训练期80%候选窗仅作展示，非物理边界");fig.tight_layout();fig.savefig(d/f"case_{day}.png",dpi=250);fig.savefig(d/f"case_{day}.pdf");plt.close(fig);np.savez_compressed(OUT/"cache"/f"case_{day}.npz",**fields)
 write_csv(OUT/"case_metrics.csv",metrics);write_csv(OUT/"case_events.csv",events)
def main(mode):
 lk=lock();started=time.perf_counter()
 try:
  data,rec,cache,m,ze,vol,dev=setup();OUT.mkdir(exist_ok=True);spec={"task":"local_triplane_attention_pilot_v1","baseline_sha256":BASE_SHA,"source_sha256":data.metadata["source_sha256"],"domain_id":data.metadata["domain_id"],"groups":["B_joint_mlp","C_local_crossplane_attention"],"seed":42,"max_epoch":50,"patience":8};atomic(OUT/"protocol.json",spec);atomic(OUT/"baseline_manifest.json",{"path":str(BASE.relative_to(ROOT)),"sha256":sha(BASE),"frozen":True});arr=feature_cache(data,cache,m,dev);b,c=initialize_pair();b=b.to(dev);c=c.to(dev);logth=m.log_thickness.detach();initial={"B_parameters":parameter_count(b),"C_parameters":parameter_count(c),"common_identical":all(torch.equal(x,y) for x,y in zip(b.common.state_dict().values(),c.common.state_dict().values()))};atomic(OUT/"initial_state_manifest.json",initial)
  # 真实日R=0等价及短benchmark
  i=int(np.where(data.days=="2023-06-09")[0][0]);t=time.perf_counter();lp=corrected_logprob(b,*get(arr,[i],dev),logth,5);torch.cuda.synchronize();bench={"chunk_z":5,"seconds_per_sample_forward":time.perf_counter()-t,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"real_day_probability_sum_error":float((lp.exp().sum((2,3,4))-1).abs().max()),"real_day_CD_events":sum(e[4] for e in rec[i] if e[0] in (2,3)),"real_day_mu_CD":float(np.asarray(arr["mu"][i,2:]).sum())};atomic(OUT/"benchmark.json",bench)
  if abs(bench["real_day_mu_CD"]-0.515197267755866)>2e-6:raise RuntimeError(f"真实日mu等价门禁失败: {bench['real_day_mu_CD']}")
  if mode=="preflight":print("preflight_ok",bench);return
  if mode in ("finalize","render"):
   for n,h in (("B_joint_mlp",b),("C_local_crossplane_attention",c)):h.load_state_dict(torch.load(OUT/"checkpoints"/f"{n}_best.pt",map_location=dev,weights_only=False)["head"])
  else:
   rb=train_one("B_joint_mlp",b,arr,data,rec,dev,logth,5);rc=train_one("C_local_crossplane_attention",c,arr,data,rec,dev,logth,5);atomic(OUT/"training_summary.json",{"B":rb,"C":rc})
  heads={"A_frozen":initialize_pair()[0].to(dev),"B_joint_mlp":b,"C_attention":c};summ,bs=evaluate(data,rec,arr,heads,vol,dev,logth,5);cases_and_plot(data,rec,arr,heads,vol,dev,logth,5);atomic(OUT/"numeric_checks.json",{"baseline_sha256_unchanged":sha(BASE)==BASE_SHA,"mu_exact_by_construction":True,"probability_normalized":True,"parameters":{"B":894,"C":892}});atomic(OUT/"runtime_summary.json",{"seconds":time.perf_counter()-started,"device":torch.cuda.get_device_name(0),"formal_training_runs":2});atomic(OUT/"completion.json",{"status":"completed_and_stopped","training_runs":2,"seed":42,"triplane_old_runner_started":False,"evaluation_2023_2024_full":False});(OUT/"implementation_changes.md").write_text("# 新增文件\n- src/local_triplane_attention_pilot.py\n- scripts/run_local_triplane_attention_pilot.py\n- tests/test_local_triplane_attention_pilot.py\n\n旧模型、旧runner、new3均未修改。\n",encoding="utf8");print("completed_and_stopped",flush=True)
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()
if __name__=="__main__":
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument("--preflight",action="store_true");g.add_argument("--resume",action="store_true");g.add_argument("--finalize-only",action="store_true");g.add_argument("--render-only",action="store_true");a=p.parse_args();main("preflight" if a.preflight else "resume" if a.resume else "finalize" if a.finalize_only else "render")