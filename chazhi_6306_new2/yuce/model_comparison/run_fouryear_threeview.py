"""固定三视图信息增益实验：XY等容量对照 vs 真实XYZ三视图。"""
import argparse,copy,csv,json,math,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Point,shape
from shapely.ops import unary_union

from fouryear_data import (build_data,load_embedded,energy_level,rolling_three_day_log_frames,
 count_history_features,prior_recent_rate,LEVELS,Z_MIN,Z_MAX)
from fouryear_model import energy_poisson_terms
from run_fouryear_energy import seed_all,configure_plot_font,full_poisson_nll,Baselines,choose_mix
from spatial_review import mask_for,groups,raw_context,write,BUDGETS

ROOT=Path(__file__).resolve().parent;OUT=ROOT/"fouryear_threeview_results"
V2=ROOT/"fouryear_counthead_v2_results";KDE=V2/"kde_spatial_baseline"
NAMES=("xy_information_control","xyz_threeview")
CN={"counthead_v2":"原counthead_v2","gaussian_kde":"80m高斯核","xy_information_control":"XY信息等容量对照","xyz_threeview":"真实三视图"}

def z_geometry(raw=None):
    raw=raw or load_embedded();e=np.asarray(raw["edges"]["Z"],np.float64)
    if e[0]!=Z_MIN or e[-1]!=Z_MAX or len(e)!=76:raise AssertionError("既有5m Z边界不符")
    thick=np.diff(e);w=thick/thick.sum();cuts=np.linspace(Z_MIN,Z_MAX,5);over=np.maximum(0,np.minimum(e[1:,None],cuts[None,1:])-np.maximum(e[:-1,None],cuts[None,:-1]));agg=over/np.maximum(over.sum(0,keepdims=True),1e-12)
    return e,thick,w,cuts,agg

def build_projections(data):
    raw=load_embedded();ze,thick,w,cuts,agg=z_geometry(raw);D,G,Y,X=data.counts.shape;Z=len(ze)-1
    xy=np.zeros_like(data.counts);xz=np.zeros((D,G,Z,X),np.int16);yz=np.zeros((D,G,Z,Y),np.int16)
    selected=[f for f in raw["polygons"] if f.get("properties",{}).get("id") in {"6306_reference","6305_mined_reference"}];domain=unary_union([shape(f["geometry"]) for f in selected]);di={d:i for i,d in enumerate(data.days)}
    rows=[]
    for day,events in raw["events"].items():
        if day not in di:continue
        for _,x,y,z,row,flag,en in events:
            if not (Z_MIN<=z<=Z_MAX and domain.covers(Point(x,y))):continue
            ix=np.searchsorted(data.x_edges,x,side="right")-1;iy=np.searchsorted(data.y_edges,y,side="right")-1;iz=np.searchsorted(ze,z,side="right")-1
            if iz==Z:iz=Z-1
            if not (0<=iz<Z):raise AssertionError(f"Z域内事件未映射: {row}")
            g=energy_level(float(en));i=di[day];xy[i,g,iy,ix]+=1;xz[i,g,iz,ix]+=1;yz[i,g,iz,iy]+=1;rows.append(str(row))
    if not np.array_equal(xy,data.counts):raise AssertionError("三投影XY与旧counts不逐格一致")
    totals=data.counts.sum((2,3),dtype=np.int64)
    if not (np.array_equal(xz.sum((2,3),dtype=np.int64),totals) and np.array_equal(yz.sum((2,3),dtype=np.int64),totals)):raise AssertionError("三投影逐日逐能级不守恒")
    return xz,yz,ze,thick,w,cuts,agg,rows

def rolling_views(data,xz,yz,w,control):
    xyf=rolling_three_day_log_frames(data.counts)
    if not control:return xyf,rolling_three_day_log_frames(xz),rolling_three_day_log_frames(yz)
    D,G,Y,X=data.counts.shape;Z=len(w);xf=np.zeros((D,G,Z,X),np.float16);yf=np.zeros((D,G,Z,Y),np.float16)
    for i in range(2,D):
        s=data.counts[i-2:i+1].sum(0,dtype=np.int32);nx=s.sum(1);ny=s.sum(2)
        xf[i]=np.log1p(w[None,:,None]*nx[:,None,:]).astype(np.float16);yf[i]=np.log1p(w[None,:,None]*ny[:,None,:]).astype(np.float16)
    return xyf,xf,yf

class Branch(nn.Module):
    def __init__(self,valid):
        super().__init__();self.gates=nn.Conv2d(8,16,3,padding=1);self.register_buffer("valid",torch.as_tensor(valid,dtype=torch.bool))
    def forward(self,s):
        b,_,_,h,w=s.shape;x=s.new_zeros(b,4,h,w);c=torch.zeros_like(x);v=self.valid[None,None]
        for f in s.unbind(1):
            i,ff,o,g=self.gates(torch.cat((f,x),1)).chunk(4,1);c=(torch.sigmoid(ff)*c+torch.sigmoid(i)*torch.tanh(g))*v;x=torch.sigmoid(o)*torch.tanh(c)*v
        return x

class ThreeViewModel(nn.Module):
    def __init__(self,area,xvalid,yvalid,zvalid,agg):
        super().__init__();self.xy=Branch(area>0);self.xz=Branch(zvalid[:,None]&xvalid[None,:]);self.yz=Branch(zvalid[:,None]&yvalid[None,:]);self.register_buffer("agg",torch.as_tensor(agg.T,dtype=torch.float32));self.fuse=nn.Conv2d(36,4,1);self.spatial=nn.Conv2d(4,4,1);self.total_hidden=nn.Linear(20,32);self.total_out=nn.Linear(32,4)
        a=torch.as_tensor(area,dtype=torch.float32);self.register_buffer("valid",a>0);self.register_buffer("log_area",torch.where(a>0,a.log(),torch.zeros_like(a)));nn.init.zeros_(self.spatial.weight);nn.init.zeros_(self.spatial.bias);nn.init.zeros_(self.total_out.weight);nn.init.zeros_(self.total_out.bias)
    def forward(self,xy,xz,yz,hist,base):
        fxy=self.xy(xy);fxz=self.xz(xz);fyz=self.yz(yz);b,_,Y,X=fxy.shape
        ax=torch.einsum("kz,bczx->bckx",self.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1)
        ay=torch.einsum("kz,bczy->bcky",self.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X)
        fused=(fxy+F.silu(self.fuse(torch.cat((fxy,ax,ay),1))))*self.valid[None,None]
        v=self.valid[None,None];den=v.sum((-2,-1));mean=fused.sum((-2,-1))/den;maximum=fused.masked_fill(~v,-torch.inf).amax((-2,-1))
        with torch.cuda.amp.autocast(enabled=False):delta=self.total_out(F.silu(self.total_hidden(torch.cat((mean.float(),maximum.float(),hist.float()),1))));mu=torch.exp(torch.log(base.float())+delta)
        logits=(self.spatial(fused)+self.log_area[None,None]).masked_fill(~v,-torch.inf);logp=F.log_softmax(logits.flatten(2),2).reshape_as(logits);return mu,logp

class Cache:
    def __init__(self,data,xz,yz,w,control,device):
        started=time.perf_counter();a,b,c=rolling_views(data,xz,yz,w,control);dtype=torch.float16 if device.type=="cuda" else torch.float32;self.xy=torch.from_numpy(a).to(device=device,dtype=dtype);self.xz=torch.from_numpy(b).to(device=device,dtype=dtype);self.yz=torch.from_numpy(c).to(device=device,dtype=dtype);self.target=torch.from_numpy(data.counts).to(device);h=count_history_features(data.counts);base,means=prior_recent_rate(data.counts,data.splits["train"]);self.hist=torch.from_numpy(np.log1p(h).astype(np.float32)).to(device);self.base=torch.from_numpy(base.astype(np.float32)).to(device);self.device=device;self.seconds=time.perf_counter()-started;self.means=means
    def batches(self,ids,batch,shuffle=False,seed=42):
        q=torch.as_tensor(np.asarray(ids),device=self.device);q=q[q>=9]
        if shuffle:q=q[torch.randperm(len(q),generator=torch.Generator(device=self.device).manual_seed(seed),device=self.device)]
        for s in range(0,len(q),batch):
            z=q[s:s+batch];seq=lambda a:torch.stack([a.index_select(0,z-o) for o in range(7,0,-1)],1)
            yield seq(self.xy),seq(self.xz),seq(self.yz),self.target[z].float(),self.hist[z],self.base[z],z

def make_model(data,ze,agg,device):
    return ThreeViewModel(data.areas,data.areas.sum(0)>0,data.areas.sum(1)>0,np.diff(ze)>0,agg).to(device)

def split_terms(model,cache,ids,batch):
    model.eval();cs=np.zeros(4);ps=np.zeros(4);n=0
    with torch.no_grad():
        for xy,xz,yz,y,h,b,_ in cache.batches(ids,batch):
            with torch.cuda.amp.autocast(enabled=cache.device.type=="cuda"):mu,lp=model(xy,xz,yz,h,b);c,p=energy_poisson_terms(mu,lp,y)
            cs+=c.sum(0).double().cpu().numpy();ps+=p.sum(0).double().cpu().numpy();n+=len(y)
    return cs/n,ps/n

def train_one(data,cache,ze,agg,seed,epochs,patience,batch,lr):
    seed_all(seed);m=make_model(data,ze,agg,cache.device);opt=torch.optim.Adam(m.parameters(),lr=lr);sc=torch.cuda.amp.GradScaler(enabled=cache.device.type=="cuda");tr,va=data.splits["train"],data.splits["validation"];vc,vp=split_terms(m,cache,va,batch);hist=[{"epoch":0,"validation_count_by_level":vc.tolist(),"validation_position_by_level":vp.tolist(),"validation_joint":float((vc+vp).sum())}];best=(hist[0]["validation_joint"],0,copy.deepcopy(m.state_dict()));stale=0;t=time.perf_counter();torch.cuda.reset_peak_memory_stats() if cache.device.type=="cuda" else None
    for ep in range(1,epochs+1):
        m.train();cs=np.zeros(4);ps=np.zeros(4);n=0
        for xy,xz,yz,y,h,b,_ in cache.batches(tr,batch,True,seed+ep):
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cache.device.type=="cuda"):mu,lp=m(xy,xz,yz,h,b);c,p=energy_poisson_terms(mu,lp,y);loss=(c+p).mean(0).sum()
            sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update();cs+=c.detach().sum(0).double().cpu().numpy();ps+=p.detach().sum(0).double().cpu().numpy();n+=len(y)
        vc,vp=split_terms(m,cache,va,batch);joint=float((vc+vp).sum());hist.append({"epoch":ep,"train_count_by_level":(cs/n).tolist(),"train_position_by_level":(ps/n).tolist(),"validation_count_by_level":vc.tolist(),"validation_position_by_level":vp.tolist(),"validation_joint":joint});print(f"seed={seed} epoch={ep} joint={joint:.5f}",flush=True)
        if joint<best[0]-1e-7:best=(joint,ep,copy.deepcopy(m.state_dict()));stale=0
        else:
            stale+=1
            if stale>=patience:break
    m.load_state_dict(best[2]);peak=torch.cuda.max_memory_allocated()/2**20 if cache.device.type=="cuda" else 0;return m,hist,best[1],time.perf_counter()-t,peak

def infer(m,cache,ids,batch):
    m.eval();out={}
    with torch.no_grad():
        for xy,xz,yz,_,h,b,ii in cache.batches(ids,batch):
            with torch.cuda.amp.autocast(enabled=cache.device.type=="cuda"):mu,lp=m(xy,xz,yz,h,b)
            p=lp.double().exp().cpu().numpy();u=mu.float().cpu().numpy()
            for j,i in enumerate(ii.cpu().tolist()):out[i]=(u[j],p[j]/p[j].sum((1,2),keepdims=True))
    return out

def evaluate(data,pred,split,name,seed):
    daily=[];acc={}
    for i in data.splits[split]:
        mu,p=pred[int(i)];y=data.counts[i].astype(float)
        for g,(rate,space,target) in enumerate(groups(mu,p,y)):
            l=LEVELS[g] if g<4 else "C+D";n=int(target.sum());pos=float(-(target[target>0]*np.log(space[target>0])).sum()) if n else 0;hit={b:int(target[mask_for(space,data.areas,b)[0]].sum()) for b in BUDGETS};a=acc.setdefault(l,{"days":0,"events":0,"pred":0.,"mae":0.,"nll":0.,"pos":0.,**{f"h{b}":0 for b in BUDGETS}});a["days"]+=1;a["events"]+=n;a["pred"]+=rate;a["mae"]+=abs(n-rate);a["nll"]+=full_poisson_nll(rate,n);a["pos"]+=pos
            for b in BUDGETS:a[f"h{b}"]+=hit[b]
            daily.append({"date":data.days[i],"split":split,"model":name,"seed":seed,"level":l,"production_status":data.status[i],"observed":n,"predicted_mu":rate,"count_poisson_nll":full_poisson_nll(rate,n),"position_nll":pos if n else "NA","hit_events_10pct":hit[.1],"daily_coverage_10pct":hit[.1]/n if n else "NA"})
    rows=[]
    for l,a in acc.items():
        r={"split":split,"model":name,"seed":seed,"level":l,"observed_events":a["events"],"predicted_total":a["pred"],"daily_mae":a["mae"]/a["days"],"poisson_nll_per_day":a["nll"]/a["days"],"position_nll_per_event":a["pos"]/a["events"]}
        for b in BUDGETS:r[f"coverage_{100*b:g}pct"]=a[f"h{b}"]/a["events"]
        rows.append(r)
    return rows,daily

def aggregate_status(daily):
    out=[]
    for k in sorted({(r["split"],r["model"],str(r["seed"]),r["level"],r["production_status"]) for r in daily}):
        z=[r for r in daily if (r["split"],r["model"],str(r["seed"]),r["level"],r["production_status"])==k];n=sum(r["observed"] for r in z);out.append({"split":k[0],"model":k[1],"seed":k[2],"level":k[3],"production_status":k[4],"days":len(z),"actual_events":n,"event_days":sum(r["observed"]>0 for r in z),"daily_mae":np.mean([abs(r["observed"]-r["predicted_mu"]) for r in z]),"poisson_nll_per_day":np.mean([r["count_poisson_nll"] for r in z]),"position_nll_per_event":sum(float(r["position_nll"]) for r in z if r["position_nll"]!="NA")/n if n else "NA","coverage_10pct":sum(r["hit_events_10pct"] for r in z)/n if n else "NA"})
    return out

def summarize(metrics):
    fields=["predicted_total","daily_mae","poisson_nll_per_day","position_nll_per_event","coverage_1pct","coverage_2.5pct","coverage_5pct","coverage_10pct","coverage_20pct"];out=[]
    for split in ("validation","evaluation"):
        for m in NAMES:
            for l in (*LEVELS,"C+D"):
                z=[r for r in metrics if r["split"]==split and r["model"]==m and r["level"]==l];q={"split":split,"model":m,"level":l,"observed_events":z[0]["observed_events"]}
                for f in fields:v=[float(r[f]) for r in z];q[f+"_mean"]=np.mean(v);q[f+"_min"]=min(v);q[f+"_max"]=max(v)
                out.append(q)
    return out

def paired(metrics):
    out=[]
    for split in ("validation","evaluation"):
        for seed in (42,43,44):
            for l in (*LEVELS,"C+D"):
                a=next(r for r in metrics if r["split"]==split and r["seed"]==seed and r["model"]==NAMES[0] and r["level"]==l);b=next(r for r in metrics if r["split"]==split and r["seed"]==seed and r["model"]==NAMES[1] and r["level"]==l);out.append({"split":split,"seed":seed,"level":l,**{f"threeview_minus_control_{f}":float(b[f])-float(a[f]) for f in ["daily_mae","poisson_nll_per_day","position_nll_per_event","coverage_1pct","coverage_2.5pct","coverage_5pct","coverage_10pct","coverage_20pct"]}})
    return out

def plots(metrics,daily,kde_summary):
    configure_plot_font();summ=summarize(metrics);lk={(r["split"],r["model"],r["level"]):r for r in summ};ks={(r["split"],r["model"],r["level"]):r for r in kde_summary}
    fig,axs=plt.subplots(1,5,figsize=(21,4),sharey=True,layout="constrained")
    for ax,l in zip(axs,(*LEVELS,"C+D")):
        for m in ("counthead_v2","gaussian_kde",*NAMES):
            if m in NAMES:r=lk[("evaluation",m,l)];v=[r[f"coverage_{100*b:g}pct_mean"] for b in BUDGETS];lo=[r[f"coverage_{100*b:g}pct_min"] for b in BUDGETS];hi=[r[f"coverage_{100*b:g}pct_max"] for b in BUDGETS]
            else:
                z=[x for x in kde_summary if x["split"]=="evaluation" and x["model"]==m and x["level"]==l];v=[np.mean([float(x[f"coverage_{100*b:g}pct"]) for x in z]) for b in BUDGETS];lo=[min(float(x[f"coverage_{100*b:g}pct"]) for x in z) for b in BUDGETS];hi=[max(float(x[f"coverage_{100*b:g}pct"]) for x in z) for b in BUDGETS]
            ax.plot(BUDGETS,v,marker="o",label=CN[m]);ax.fill_between(BUDGETS,lo,hi,alpha=.12)
        ax.set_title(l);ax.grid(alpha=.2);ax.set_xlabel("有效面积预算")
    axs[0].set_ylabel("事件覆盖率");axs[-1].legend(fontsize=7);fig.savefig(OUT/"五能级多预算覆盖率.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(15,5),layout="constrained");z=[r for r in daily if r["split"]=="evaluation" and r["level"]=="C+D" and r["seed"]==42];dates=sorted({r["date"] for r in z});by={(r["model"],r["date"]):r for r in z};ax.plot(np.asarray(dates,dtype="datetime64[D]"),[by[(NAMES[0],d)]["observed"] for d in dates],c="black",lw=.7,label="目录实际")
    for m in NAMES:ax.plot(np.asarray(dates,dtype="datetime64[D]"),[by[(m,d)]["predicted_mu"] for d in dates],lw=1,label=CN[m])
    ax.legend();ax.grid(alpha=.2);ax.set_title("C+D逐日总量（seed42）");fig.savefig(OUT/"CplusD逐日总量.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(15,5),layout="constrained")
    for m in NAMES:
        zz=[r for r in z if r["model"]==m];n=np.array([r["observed"] for r in zz]);h=np.array([r["hit_events_10pct"] for r in zz]);v=np.full(len(zz),np.nan)
        for j in range(len(v)):den=n[max(0,j-6):j+1].sum();v[j]=h[max(0,j-6):j+1].sum()/den if den else np.nan
        ax.plot(np.asarray([r["date"] for r in zz],dtype="datetime64[D]"),v,label=CN[m])
    ax.set_ylim(-.03,1.03);ax.grid(alpha=.2);ax.legend();ax.set_title("C+D 7日滚动10%面积覆盖率（seed42）");fig.savefig(OUT/"CplusD_7日滚动覆盖率.png",dpi=160);plt.close(fig)

def run(seeds=(42,43,44),epochs=50,patience=8,batch=32,lr=.001):
    OUT.mkdir(exist_ok=False);data=build_data();xz,yz,ze,th,w,cuts,agg,rows=build_projections(data);dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");ids=np.r_[data.splits["validation"],data.splits["evaluation"]];metrics=[];daily=[];runs={};preds={}
    params=None
    for name,control in ((NAMES[0],True),(NAMES[1],False)):
        cache=Cache(data,xz,yz,w,control,dev)
        for seed in seeds:
            m,hist,ep,sec,peak=train_one(data,cache,ze,agg,seed,epochs,patience,batch,lr);pc=sum(x.numel() for x in m.parameters());params=pc if params is None else params;assert pc==params
            torch.save({"state_dict":m.state_dict(),"model":name,"seed":seed,"selected_epoch":ep,"z_edges":ze.tolist(),"height_bins":cuts.tolist()},OUT/f"{name}_seed{seed}.pt");pred=infer(m,cache,ids,batch);preds[(name,seed)]=pred
            for split in ("validation","evaluation"):a,b=evaluate(data,pred,split,name,seed);metrics+=a;daily+=b
            runs[f"{name}_seed{seed}"]={"selected_epoch":ep,"epoch0_selected":ep==0,"elapsed_seconds":sec,"peak_gpu_MiB":peak,"history":hist,"cache_seconds":cache.seconds}
            # 检查点重载预测一致（固定一个验证样本）。
            r=make_model(data,ze,agg,dev);r.load_state_dict(torch.load(OUT/f"{name}_seed{seed}.pt",map_location=dev)["state_dict"]);q=infer(r,cache,[int(data.splits['validation'][0])],1);i=int(data.splits['validation'][0]);np.testing.assert_allclose(q[i][0],pred[i][0],rtol=1e-6,atol=1e-8);np.testing.assert_allclose(q[i][1],pred[i][1],rtol=0,atol=1e-5);np.testing.assert_allclose(q[i][1].sum((1,2)),1,rtol=0,atol=1e-12)
        del cache
    # 同种子初始参数一致由确定性重建显式验证。
    for seed in seeds:
        seed_all(seed);a=make_model(data,ze,agg,dev);seed_all(seed);b=make_model(data,ze,agg,dev);assert all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values()))
    write(OUT/"metrics_by_level.csv",metrics);write(OUT/"daily_predictions.csv",daily);write(OUT/"metrics_by_production.csv",aggregate_status(daily));write(OUT/"seed_summary.csv",summarize(metrics));write(OUT/"paired_differences.csv",paired(metrics))
    kde_summary=list(csv.DictReader((KDE/"spatial_summary.csv").open(encoding="utf-8-sig")));plots(metrics,daily,kde_summary)
    # D事件命中矩阵，新增两组seed42并保留原参照/KDE。
    de=list(csv.DictReader((KDE/"D_events.csv").open(encoding="utf-8-sig")));dr=[]
    for r in de:
        i=int(np.where(data.days==r["date"])[0][0]);ix=np.searchsorted(data.x_edges,float(r["X"]),side="right")-1;iy=np.searchsorted(data.y_edges,float(r["Y"]),side="right")-1;q=dict(r)
        for name in NAMES:q[name+"_hit_10pct"]=bool(mask_for(preds[(name,42)][i][1][3],data.areas,.1)[0][iy,ix])
        dr.append(q)
    write(OUT/"D_events.csv",dr);configure_plot_font();fig,ax=plt.subplots(figsize=(11,4),layout="constrained");methods=["counthead_v2_hit_10pct","gaussian_kde_hit_10pct",NAMES[0]+"_hit_10pct",NAMES[1]+"_hit_10pct"];mat=np.array([[str(r[m]).lower()=="true" for m in methods] for r in dr]).T;ax.imshow(mat,aspect="auto",cmap="RdYlGn",vmin=0,vmax=1);ax.set_yticks(range(4),[CN["counthead_v2"],CN["gaussian_kde"],CN[NAMES[0]],CN[NAMES[1]]]);ax.set_xticks(range(10),[r["date"] for r in dr],rotation=45,ha="right");ax.set_title("后期全部10条D事件：10%面积预算命中矩阵（seed42）");fig.savefig(OUT/"D事件命中矩阵.png",dpi=160);plt.close(fig)
    config={"pending_data":"监测目录事件；后期历史评价，不称独立盲测","source_sha256":data.metadata["source_sha256"],"command":"python yuce/model_comparison/run_fouryear_threeview.py","device":str(dev),"device_name":torch.cuda.get_device_name(0) if dev.type=="cuda" else "CPU","seeds":list(seeds),"epochs":epochs,"patience":patience,"batch":batch,"lr":lr,"amp":dev.type=="cuda","parameter_count_each":params,"array_axes":{"XY":"[day,level,Y,X]","XZ":"[day,level,Z,X]","YZ":"[day,level,Z,Y]"},"z_edges":ze.tolist(),"z_effective_thickness":th.tolist(),"height_bin_edges":cuts.tolist(),"height_overlap_weights_Z_by_bin":agg.tolist(),"runs":runs,"data":data.metadata};(OUT/"run_config_and_history.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf8")
    report(data,metrics,summarize(metrics),kde_summary,runs,params)
    print("completed",OUT)

def report(data,metrics,summ,kde,runs,params):
    lines=["# 三视图输入对照实验", "","> **pending-data**：预测对象是监测目录事件；无记录日不能解释为真实无事件。后期数据已在前序方法比较中查看，本报告称“后期历史评价”。","","## 固定实现","",f"- 两组使用完全相同的三分支模型，每组参数量 `{params}`；hidden=4、三分支单层3×3 ConvLSTM、固定四个等厚高度特征区间。","- 对照组辅助XZ/YZ仅由XY边际按Z格有效厚度展开，不读取真实Z；真实组三投影来自完全相同事件。","- 标签仍为原始次日XY计数；损失、总量头、空间头、训练顺序、AMP和选轮规则与v2一致。C+D先合并lambda。","","## 后期历史评价（三种子均值）","","|能级|方法|日MAE|Poisson NLL/日|位置NLL|10%覆盖率|","|---|---|---:|---:|---:|---:|"]
    lk={(r["split"],r["model"],r["level"]):r for r in summ}
    for l in (*LEVELS,"C+D"):
        for m in NAMES:
            r=lk[("evaluation",m,l)];lines.append(f"|{l}|{CN[m]}|{r['daily_mae_mean']:.4f}|{r['poisson_nll_per_day_mean']:.4f}|{r['position_nll_per_event_mean']:.4f}|{r['coverage_10pct_mean']:.4f} [{r['coverage_10pct_min']:.4f},{r['coverage_10pct_max']:.4f}]|")
    lines += ["","## 解释规则与结论","","主要因果比较是“真实三视图 vs XY信息等容量对照”；与原counthead_v2的差异不能全部归因于高度信息。与固定80m KDE的比较用于判断竞争力。完整1/2.5/5/10/20%预算、生产状态样本量、同种子差值见CSV。D仅10条，不用于决定总体结论。","","后续结论必须按正式结果归入：三视图同时超过对照和KDE；改善对照但仍未超过KDE；未发现稳定增益；或不同能级/指标方向不一。本轮不调参、不开始六视图、不追加插值或地质融合。","","## 文件","","- `run_config_and_history.json`、六个检查点；","- `metrics_by_level.csv`、`daily_predictions.csv`、`metrics_by_production.csv`；","- `seed_summary.csv`、`paired_differences.csv`、`D_events.csv`；","- 四张主图；","- 浏览入口由本脚本 `--serve` 提供。"]
    (OUT/"README_中文.md").write_text("\n".join(lines),encoding="utf8")

def serve():
    # 复用已有静态浏览页面；本轮结果入口先提供文件导航，动态地图由预测CSV/检查点可追溯重建。
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    import os;os.chdir(OUT);print("http://127.0.0.1:8770/");ThreadingHTTPServer(("127.0.0.1",8770),SimpleHTTPRequestHandler).serve_forever()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--serve",action="store_true");p.add_argument("--seeds",default="42,43,44");p.add_argument("--epochs",type=int,default=50);p.add_argument("--patience",type=int,default=8);p.add_argument("--batch",type=int,default=32);p.add_argument("--lr",type=float,default=.001);a=p.parse_args();serve() if a.serve else run(tuple(map(int,a.seeds.split(','))),a.epochs,a.patience,a.batch,a.lr)