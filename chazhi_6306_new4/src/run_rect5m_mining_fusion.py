"""new3历史采动融合有限对照：B/C三种子与S0/S1固定计数参照。"""
import os,subprocess
def lock_gpu():
    z=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total","--format=csv,noheader,nounits"],text=True,encoding="utf8");q=[[x.strip() for x in r.split(",")] for r in z.splitlines()];h=[r for r in q if "RTX 4080 SUPER" in r[0]]
    if len(h)!=1:raise RuntimeError(f"必须唯一定位RTX 4080 SUPER: {q}")
    os.environ["CUDA_VISIBLE_DEVICES"]=h[0][1];return {"name":h[0][0],"uuid":h[0][1],"memory_total_MiB":float(h[0][2])}
GPU=lock_gpu()
import argparse,csv,hashlib,json,time,platform
from pathlib import Path
import numpy as np,torch
from scipy.optimize import minimize
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections,write
from run_fouryear_kde_threeview import TrueProjectionCache,sha256
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol as base_protocol,save,load
from mining_features import build as build_mining,groups as mining_groups,DAILY,RAW
from mining_fusion import make_model,train,mining_batch
from thesis_plot_style import configure_thesis_style,save_figure

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/rect5m_mining_fusion";OLD=ROOT/"results/rect5m_xyz_main";PROTECT=ROOT/"results/mining_fusion_protected_sha256.json"
SEEDS=(42,43,44);B="mining_mask_control";C="mining_history";A="direct_xyz";KDE="gaussian_kde_3d";S0="poisson_mask_control";S1="poisson_history";NAMES=(B,C)
def csvrows(p):return list(csv.DictReader(Path(p).open(encoding="utf-8-sig")))
def dumpcsv(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:p.write_text("",encoding="utf-8-sig");return
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields:fields.append(k)
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def protect():
    q=json.loads(PROTECT.read_text(encoding="utf8"));bad=[p for p,h in q.items() if not Path(p).exists() or sha256(Path(p))!=h]
    if bad:raise RuntimeError(f"旧正式结果保护失败: {bad[:3]}")
def spec(data,name,seed,meta):
    q=base_protocol(data,name,seed);q.update({"code_version":"rect5m_mining_fusion_v1","production_daily_sha256":meta["daily_sha256"],"production_raw_sha256":meta["raw_sha256"],"availability":meta["availability"],"q95_train_advance_m":meta["q95_train_advance_m"],"feature_order":list(meta["feature_order"]),"fusion":"10-16-28;Fi*(1+.5tanh(gamma))+.5tanh(beta);mu .75tanh(delta_m);all-missing neutral","group":name});q.pop("protocol_sha256",None);q["protocol_sha256"]=hashlib.sha256(json.dumps(q,sort_keys=True,ensure_ascii=False).encode()).hexdigest();return q
def setup():
    if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("禁止CPU或错误GPU回退")
    dev=torch.device("cuda:0");data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);xp.verify_sparse(data,rec,xz,yz,ze);cache=TrueProjectionCache(data,xz,yz,w,dev);f,trace,meta=build_mining(data.days,data.splits["train"]);ft=torch.from_numpy(f).to(dev);vol=np.diff(ze)[:,None,None]*data.areas[None];return data,ze,agg,rec,cache,f,ft,trace,meta,vol,dev
def predictor(model,cache,rec,ft,control,batch=16):
    class P:
      def many(self,ids):
       with torch.inference_mode(),torch.cuda.amp.autocast(True):
        x,a,z,y,h,r=xp.sequences(cache,ids);mu,lxy,lrz=model(x,a,z,h,r,mining_batch(ft,ids,cache.device,control));mu,p=xp.dense_prob(mu,lxy,lrz)
       return mu.cpu().numpy().astype(float),p.cpu().numpy()
      def __call__(self,i):return tuple(x[0] for x in self.many([i]))
    return P()
def fit_poisson(data,cache,f,control):
    hist=cache.hist.float().cpu().numpy();base=cache.base.float().cpu().numpy();target=data.counts.sum((2,3),dtype=np.float64);x=np.c_[hist,f];x[:,12:17]=0 if control else x[:,12:17];ids=np.asarray(data.splits["train"]);rows=[];coef=[]
    for g in range(4):
        X=x[ids];y=target[ids,g];off=np.log(base[ids,g]);
        def fg(w):eta=off+w[0]+X@w[1:];mu=np.exp(np.clip(eta,-30,30));loss=np.mean(mu-y*eta)+.005*np.dot(w[1:],w[1:]);grad=np.r_[np.mean(mu-y),X.T@(mu-y)/len(y)+.01*w[1:]];return loss,grad
        z=minimize(fg,np.zeros(X.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":500,"ftol":1e-12});coef.append(z.x);rows.append({"level":LEVELS[g],"success":z.success,"message":z.message,"iterations":z.nit,"objective":z.fun,"gradient_inf":float(np.abs(z.jac).max()),**{f"coef_{j}":v for j,v in enumerate(z.x)}})
    return np.asarray(coef),rows,x,base
def regression_predictor(data,rec,mean,vol,band,coef,x,base):
    class P:
      def __call__(self,i):
       mu=np.exp(np.log(base[i])+coef[:,0]+coef[:,1:]@x[i]);return mu,xp.kde_probability(data,rec,i,mean,vol,band)
    return P()
def old_rows(name):
    return [r for r in csvrows(OLD/"metrics_by_level.csv") if r["model"]==name],[r for r in csvrows(OLD/"daily_predictions.csv") if r["model"]==name],[r for r in csvrows(OLD/"metrics_by_production.csv") if r["model"]==name],[r for r in csvrows(OLD/"D_events.csv") if r["model"]==name]
def evaluate_cached(data,rec,vol,split,name,seed,pred,key):
    p=OUT/"evaluation_cache"/f"{name}_seed{seed}_{split}.json";p.parent.mkdir(exist_ok=True);old=json.loads(p.read_text(encoding="utf8")) if p.exists() else {}
    if old.get("key")==key:return old["metrics"],old["daily"],old["production"],old["d_events"]
    a,b,c,d=xp.evaluate_stream(data,rec,vol,split,name,seed,pred);p.write_text(json.dumps({"key":key,"metrics":a,"daily":b,"production":c,"d_events":d},ensure_ascii=False),encoding="utf8");return a,b,c,d
def add_brier(metrics,daily):
    for r in daily:r["count_brier"]=(float(r["predicted_mu"])-float(r["observed"]))**2
    for r in metrics:
        q=[x for x in daily if x["split"]==r["split"] and x["model"]==r["model"] and str(x["seed"])==str(r["seed"]) and x["level"]==r["level"]];r["count_brier_per_day"]=float(np.mean([x["count_brier"] for x in q]))
def summary(metrics):
    fields=("daily_mae","poisson_nll_per_day","count_brier_per_day","xyz_position_nll_per_event","xy_position_nll_per_event","conditional_height_nll_per_event","volume_coverage_5pct","volume_coverage_10pct") ;out=[]
    for sp in ("validation","evaluation"):
      for m in (A,KDE,B,C,S0,S1):
       for lev in (*LEVELS,"C+D"):
        z=[r for r in metrics if r["split"]==sp and r["model"]==m and r["level"]==lev]
        if not z:continue
        q={"split":sp,"model":m,"level":lev,"seeds":len(z)}
        for k in fields:
         a=[float(r[k]) for r in z];q[k+"_mean"]=np.mean(a);q[k+"_min"]=min(a);q[k+"_max"]=max(a)
        out.append(q)
    return out
def paired(metrics):
    fields=("daily_mae","poisson_nll_per_day","count_brier_per_day","xyz_position_nll_per_event","xy_position_nll_per_event","conditional_height_nll_per_event","volume_coverage_10pct");out=[]
    for sp in ("validation","evaluation"):
     for seed in SEEDS:
      for lev in (*LEVELS,"C+D"):
       b=next(r for r in metrics if r["split"]==sp and r["model"]==B and int(r["seed"])==seed and r["level"]==lev);c=next(r for r in metrics if r["split"]==sp and r["model"]==C and int(r["seed"])==seed and r["level"]==lev);a=next(r for r in metrics if r["split"]==sp and r["model"]==A and int(r["seed"])==seed and r["level"]==lev);out.append({"split":sp,"seed":seed,"level":lev,**{f"history_minus_mask_{k}":float(c[k])-float(b[k]) for k in fields},**{f"history_minus_direct_{k}":float(c[k])-float(a[k]) for k in fields}})
    for sp in ("validation","evaluation"):
     for lev in (*LEVELS,"C+D"):
      a=next(r for r in metrics if r["split"]==sp and r["model"]==S0 and r["level"]==lev);b=next(r for r in metrics if r["split"]==sp and r["model"]==S1 and r["level"]==lev);out.append({"split":sp,"seed":"baseline","level":lev,**{f"poisson_history_minus_mask_{k}":float(b[k])-float(a[k]) for k in fields}})
    return out
def plots(data,f,summary_rows,daily,pair):
    d=OUT/"paper_figures";d.mkdir(exist_ok=True);configure_thesis_style();dates=np.asarray(data.days,dtype="datetime64[D]");fig,ax=plt.subplots(5,1,figsize=(6.22,7),sharex=True,layout="constrained")
    for k,a in enumerate(ax):a.plot(dates,np.where(f[:,5+k]>0,f[:,k],np.nan),lw=.7);a.scatter(dates[f[:,5+k]==0],np.zeros((f[:,5+k]==0).sum()),s=1,c="gray");a.set_ylabel(("a1","S3","S7","L","R")[k]);a.grid(alpha=.2)
    save_figure(fig,d/"mining_feature_coverage");plt.close(fig);z=[r for r in daily if r["split"]=="evaluation" and r["level"]=="C+D" and str(r["seed"]) in ("42","baseline")];fig,a=plt.subplots(figsize=(6.22,3),layout="constrained")
    for m in (A,B,C,S0,S1):
      q=[r for r in z if r["model"]==m];a.plot(np.asarray([r["date"] for r in q],dtype="datetime64[D]"),[float(r["predicted_mu"]) for r in q],lw=.6,label=m)
    q=[r for r in z if r["model"]==C];a.plot(np.asarray([r["date"] for r in q],dtype="datetime64[D]"),[float(r["observed"]) for r in q],c="black",lw=.6,label="observed");a.legend(fontsize=6,ncol=2);a.set_ylabel("C+D 次数/日");save_figure(fig,d/"CplusD_daily_total");plt.close(fig)
    dumpcsv(d/"plot_source_summary.csv",summary_rows);dumpcsv(d/"plot_source_paired.csv",pair);(d/"captions_中文.md").write_text("采动特征仅使用D-8至D-2；灰点表示资料无效而非零。日总量图固定seed42，后期仅称历史评价。\n",encoding="utf8")
def verify(state):
    data,ze,agg,rec,cache,f,ft,trace,meta,vol,dev=state;protect();rates={sp:{k:float(f[data.splits[sp],5+k].mean()) for k in range(5)} for sp in data.splits};assert min(q[0] for q in rates.values())>=.8 and meta["raw_sha256"]=="508f59eb8b829472593278501c73a1254cef4d954bdf790c1f7f0ba1d52858f3";i=int(data.splits["train"][20]);x,a,z,y,h,r=xp.sequences(cache,[i]);m=make_model(data,ze,agg,dev,42);base=xp.make_model(data,ze,agg,dev);base.load_state_dict({k:v for k,v in m.state_dict().items() if k in base.state_dict()})
    with torch.inference_mode(),torch.cuda.amp.autocast(True):u=m(x,a,z,h,r,ft[[i]]);v=base(x,a,z,h,r)
    for aa,bb in zip(u,v):torch.testing.assert_close(aa,bb)
    del m,base;protect();q={"gpu":GPU,"torch":torch.__version__,"cuda":torch.version.cuda,"feature_valid_rates":rates,"q95":meta["q95_train_advance_m"],"old_protected_files":len(json.loads(PROTECT.read_text())),"neutral_initialization":True};OUT.mkdir(parents=True,exist_ok=True);(OUT/"verification.json").write_text(json.dumps(q,ensure_ascii=False,indent=2),encoding="utf8");return q
def run(state):
    OUT.mkdir(parents=True,exist_ok=True);data,ze,agg,rec,cache,f,ft,trace,meta,vol,dev=state;dumpcsv(OUT/"mining_feature_trace.csv",trace);dumpcsv(OUT/"mining_features.csv",[{"date":d,**{meta["feature_order"][k]:f[i,k] for k in range(10)},"history_group":mining_groups(f)[i]} for i,d in enumerate(data.days)]);runs={};metrics=[];daily=[];prod=[];drows=[]
    for old in (A,KDE):
      q=old_rows(old);metrics+=q[0];daily+=q[1];prod+=q[2];drows+=q[3]
    for name,control in ((B,True),(C,False)):
      for seed in SEEDS:
        cp=OUT/f"{name}_seed{seed}.pt";sp=spec(data,name,seed,meta)
        if cp.exists():m=make_model(data,ze,agg,dev,seed);q=load(cp,m,sp,dev)
        else:m,h,ep,sec,peak=train(data,cache,rec,ft,ze,agg,control,seed);q={"model":name,"seed":seed,"selected_epoch":ep,"elapsed_seconds":sec,"peak_allocated_MiB":peak,"history":h,"parameter_count":sum(p.numel() for p in m.parameters())};save(cp,m,q,sp)
        runs[f"{name}_{seed}"]={k:v for k,v in q.items() if k not in ("state_dict","protocol")};pred=predictor(m,cache,rec,ft,control)
        for split in ("validation","evaluation"):
          key={"checkpoint_sha256":sha256(cp),"protocol_sha256":sp["protocol_sha256"],"split":split,"evaluation":"xyz_stream_v1"};a,b,c,d=evaluate_cached(data,rec,vol,split,name,seed,pred,key);metrics+=a;daily+=b;prod+=c;drows+=d
        del m,pred;torch.cuda.empty_cache()
    mean=xp.kde_train_mean(data,rec,(4,len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1));band=10
    for name,control in ((S0,True),(S1,False)):
      coef,opt,x,base=fit_poisson(data,cache,f,control);dumpcsv(OUT/f"{name}_coefficients.csv",opt);pred=regression_predictor(data,rec,mean,vol,band,coef,x,base)
      for split in ("validation","evaluation"):
        key={"coefficients":hashlib.sha256(coef.tobytes()).hexdigest(),"split":split,"kde_z":band,"evaluation":"xyz_stream_v1"};a,b,c,d=evaluate_cached(data,rec,vol,split,name,"baseline",pred,key);metrics+=a;daily+=b;prod+=c;drows+=d
    add_brier(metrics,daily);summ=summary(metrics);pair=paired(metrics);dumpcsv(OUT/"metrics_by_level.csv",metrics);dumpcsv(OUT/"daily_predictions.csv",daily);dumpcsv(OUT/"metrics_by_production.csv",prod);dumpcsv(OUT/"D_events.csv",drows);dumpcsv(OUT/"seed_summary.csv",summ);dumpcsv(OUT/"paired_differences.csv",pair);plots(data,f,summ,daily,pair)
    cfg={"gpu":GPU,"source":data.metadata,"mining":meta,"training":runs,"kde_xy_m":80,"kde_z_m":10,"command":"python src/run_rect5m_mining_fusion.py","pending_data":"report release times and Z datum unresolved"};(OUT/"run_config_and_history.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf8");protect();manifest=[]
    for p in sorted(OUT.rglob("*")):
      if p.is_file() and p.name!="SHA256SUMS.txt":manifest.append(f"{sha256(p)}  {p.relative_to(OUT).as_posix()}")
    (OUT/"SHA256SUMS.txt").write_text("\n".join(manifest)+"\n",encoding="utf8")
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify-only",action="store_true");a=p.parse_args();state=setup();verify(state)
    if not a.verify_only:run(state)
if __name__=="__main__":main()