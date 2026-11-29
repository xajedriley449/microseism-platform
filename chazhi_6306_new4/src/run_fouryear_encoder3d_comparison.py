"""二维多投影编码与三维体素编码的受控比较。"""
import os,subprocess,csv,json,hashlib,platform,time,copy,argparse,threading
from pathlib import Path

def select_4080():
    fields="name,uuid,memory.total,memory.free,driver_version,pci.bus_id"
    text=subprocess.check_output(["nvidia-smi",f"--query-gpu={fields}","--format=csv,noheader,nounits"],text=True,encoding="utf8")
    rows=[]
    for line in text.splitlines():
        q=[x.strip() for x in line.split(",")]
        if len(q)==6:rows.append(dict(zip(fields.split(","),q)))
    hit=[r for r in rows if "RTX 4080 SUPER" in r["name"]]
    if len(hit)!=1:raise RuntimeError(f"必须唯一定位RTX 4080 SUPER，实际={rows}")
    r=hit[0]
    if float(r["memory.total"])<15000:raise RuntimeError(f"目标GPU显存异常: {r}")
    os.environ["CUDA_VISIBLE_DEVICES"]=r["uuid"]
    return r

GPU_SMI=None
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
LOCKED_UUID=None

def ensure_training_gpu():
    global GPU_SMI,LOCKED_UUID
    if GPU_SMI is None:
        GPU_SMI=select_4080();LOCKED_UUID=os.environ["CUDA_VISIBLE_DEVICES"];torch.cuda.init()
        if torch.cuda.device_count()!=1 or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("PyTorch未锁定目标NVIDIA GPU")
    return torch.device("cuda")

from fouryear_data import build_data,LEVELS
from run_fouryear_energy import seed_all,configure_plot_font,full_poisson_nll
from run_fouryear_threeview import build_projections,write,BUDGETS
from run_fouryear_kde_threeview import TrueProjectionCache,sha256
import run_fouryear_xyz_projection as xp

import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from thesis_plot_style import configure_thesis_style,PREDICTION_CMAP

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"fouryear_encoder3d_comparison_results"
OLD=xp.OUT
DIRECT="direct_xyz";ENC3D="encoder3d_xyz";KDE=xp.KDE3
METHODS=(DIRECT,ENC3D,KDE)
CN={DIRECT:"二维多投影编码",ENC3D:"三维体素编码",KDE:"固定三维KDE"}
CASE_DATES=("2023-04-18","2023-06-09","2023-08-19")

class ConvLSTM3D(nn.Module):
    def __init__(self,in_channels=8,hidden=4):
        super().__init__();self.hidden=hidden;self.gates=nn.Conv3d(in_channels+hidden,4*hidden,3,padding=1)
    def forward(self,s,valid):
        b,_,_,z,y,x=s.shape;h=s.new_zeros((b,self.hidden,z,y,x));c=torch.zeros_like(h);v=valid[None,None]
        for f in s.unbind(1):
            i,ff,o,g=self.gates(torch.cat((f,h),1)).chunk(4,1)
            c=(torch.sigmoid(ff)*c+torch.sigmoid(i)*torch.tanh(g))*v
            h=torch.sigmoid(o)*torch.tanh(c)*v
        return h

class Encoder3DModel(nn.Module):
    """单层ConvLSTM3D编码＋与direct_xyz同形状的结构化三维解码器。"""
    COMMON=("fuse","spatial","total_hidden","total_out","height_x","height_y")
    def __init__(self,area,ze,agg):
        super().__init__();a=torch.as_tensor(area,dtype=torch.float32);dz=torch.as_tensor(np.diff(ze),dtype=torch.float32)
        valid=(a>0)[None].expand(len(dz),-1,-1);self.encoder=ConvLSTM3D(8,4)
        self.register_buffer("valid3",valid);self.register_buffer("valid",a>0);self.register_buffer("log_area",torch.where(a>0,a.log(),torch.zeros_like(a)))
        self.register_buffer("agg",torch.as_tensor(agg.T,dtype=torch.float32));self.register_buffer("log_thickness",dz.log());self.register_buffer("wz",dz/dz.sum())
        # 截面权重来自边缘有效面积；归一化后分别沿Y/X做几何加权平均。
        wy=a/a.sum(0,keepdim=True).clamp_min(1);wx=a/a.sum(1,keepdim=True).clamp_min(1)
        self.register_buffer("wy",wy);self.register_buffer("wx",wx)
        self.fuse=nn.Conv2d(36,4,1);self.spatial=nn.Conv2d(4,4,1);self.total_hidden=nn.Linear(20,32);self.total_out=nn.Linear(32,4);self.height_x=nn.Conv2d(4,4,1);self.height_y=nn.Conv2d(4,4,1)
        nn.init.zeros_(self.spatial.weight);nn.init.zeros_(self.spatial.bias);nn.init.zeros_(self.total_out.weight);nn.init.zeros_(self.total_out.bias);nn.init.zeros_(self.height_x.weight);nn.init.zeros_(self.height_x.bias);nn.init.zeros_(self.height_y.weight);nn.init.zeros_(self.height_y.bias)
    def pooled(self,h):
        fxy=(h*self.wz[None,None,:,None,None]).sum(2)
        fxz=(h*self.wy[None,None,None]).sum(3)
        fyz=(h*self.wx[None,None,None]).sum(4)
        return fxy,fxz,fyz
    def forward(self,xyz,hist,base):
        fxy,fxz,fyz=self.pooled(self.encoder(xyz,self.valid3));b,_,Y,X=fxy.shape
        ax=torch.einsum("kz,bczx->bckx",self.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1)
        ay=torch.einsum("kz,bczy->bcky",self.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X)
        f=(fxy+F.silu(self.fuse(torch.cat((fxy,ax,ay),1))))*self.valid[None,None];v=self.valid[None,None]
        mean=f.sum((-2,-1))/v.sum((-2,-1));maximum=f.masked_fill(~v,-torch.inf).amax((-2,-1))
        with torch.cuda.amp.autocast(enabled=False):
            delta=self.total_out(F.silu(self.total_hidden(torch.cat((mean.float(),maximum.float(),hist.float()),1))));mu=torch.exp(torch.log(base.float())+delta)
            lxy=F.log_softmax((F.conv2d(f.float(),self.spatial.weight.float(),self.spatial.bias.float())+self.log_area[None,None]).masked_fill(~v,-torch.inf).flatten(2),2).reshape(b,4,Y,X)
            bx=F.conv2d(fxz.float(),self.height_x.weight.float(),self.height_x.bias.float());cy=F.conv2d(fyz.float(),self.height_y.weight.float(),self.height_y.bias.float())
            lrz=F.log_softmax(bx[:,:,:,None,:]+cy[:,:,:,:,None]+self.log_thickness[None,None,:,None,None],dim=2)
        return mu,lxy,lrz

def make_encoder3d(data,ze,agg,device,seed=None):
    if seed is not None:seed_all(seed)
    # 共同解码器初值来自同seed新初始化A，不使用任何已训练权重。
    a=xp.make_model(data,ze,agg,device);m=Encoder3DModel(data.areas,ze,agg).to(device)
    src=a.state_dict();dst=m.state_dict()
    for prefix in Encoder3DModel.COMMON:
        for k in [x for x in dst if x.startswith(prefix+".")]:dst[k].copy_(src[k])
    m.load_state_dict(dst);del a
    return m

class SparseXYZBatcher:
    def __init__(self,data,records,ze,cache,device):
        self.data=data;self.records=records;self.ze=ze;self.cache=cache;self.device=device;self.shape=(len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1)
        self.dz=torch.as_tensor(np.diff(ze)/np.diff(ze).sum(),device=device,dtype=torch.float32)
        # 每个三日帧只聚合一次；保留稀疏索引，不保存四年密集XYZ窗。
        self.frames=[]
        for j in range(len(data.days)):
            q={}
            for d in range(max(0,j-2),j+1):
                for g,z,y,x,n,src in records[d]:q[(g,z,y,x)]=q.get((g,z,y,x),0)+n
            self.frames.append([(*k,v) for k,v in q.items()])
    def build(self,ids):
        ids=list(map(int,ids));b=len(ids);Z,Y,X=self.shape;dt=torch.float16 if self.device.type=="cuda" else torch.float32
        out=torch.zeros((b,7,8,Z,Y,X),device=self.device,dtype=dt)
        for bi,i in enumerate(ids):
            for t,j in enumerate(range(i-7,i)):
                q=self.frames[j]
                if q:
                    ix=torch.as_tensor([[e[k] for e in q] for k in range(4)],device=self.device,dtype=torch.long);val=torch.as_tensor([e[4] for e in q],device=self.device,dtype=dt)
                    out[bi,t,ix[0],ix[1],ix[2],ix[3]]=torch.log1p(val)
                # 旧XY辅助通道是log1p(守恒高斯计数)，先还原计数、按dz分配、再log1p。
                gxy=torch.expm1(self.cache.xy[j,4:8].float())
                out[bi,t,4:8]=torch.log1p(gxy[:,None]*self.dz[None,:,None,None]).to(dt)
        q=torch.as_tensor(ids,device=self.device);return out,self.cache.target[q].float(),self.cache.hist[q],self.cache.base[q]

def direct_loss(mu,lxy,lrz,target,events):
    n=target.flatten(2).sum(2).float();count=mu.float()-n*mu.float().log();pos=torch.zeros_like(count)
    if len(events):
        b,g,z,y,x,w=events.T;pos.view(-1).scatter_add_(0,b*4+g,-w*(lxy[b,g,y,x]+lrz[b,g,z,y,x]))
    return count,pos

def validation_terms(model,batcher,records,ids,batch):
    model.eval();cs=torch.zeros(4,device=batcher.device,dtype=torch.float64);ps=torch.zeros_like(cs);n=0
    with torch.inference_mode():
        for s in range(0,len(ids),batch):
            ii=np.asarray(ids[s:s+batch]);x,y,h,r=batcher.build(ii)
            with torch.cuda.amp.autocast(enabled=True):mu,lxy,lrz=model(x,h,r)
            a,b=direct_loss(mu,lxy,lrz,y,xp.batch_events(records,ii,batcher.device));cs+=a.sum(0).double();ps+=b.sum(0).double();n+=len(ii)
    return (cs/n).cpu().numpy(),(ps/n).cpu().numpy()

def train_one(data,batcher,records,ze,agg,seed,epochs,patience,effective,micro,val_batch,lr=.001):
    m=make_encoder3d(data,ze,agg,batcher.device,seed);opt=torch.optim.Adam(m.parameters(),lr=lr);sc=torch.cuda.amp.GradScaler(True)
    vc,vp=validation_terms(m,batcher,records,data.splits["validation"],val_batch);hist=[{"epoch":0,"validation_count_by_level":vc.tolist(),"validation_xyz_by_level":vp.tolist(),"validation_joint":float((vc+vp).sum())}];best=(hist[0]["validation_joint"],0,copy.deepcopy(m.state_dict()));stale=0;t0=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for ep in range(1,epochs+1):
        m.train();order=torch.as_tensor(np.asarray([i for i in data.splits["train"] if i>=9]),device=batcher.device);order=order[torch.randperm(len(order),generator=torch.Generator(device=batcher.device).manual_seed(seed+ep),device=batcher.device)].cpu().numpy();tc=np.zeros(4);tp=np.zeros(4);seen=0
        for j in range(0,len(order),effective):
            chunk=order[j:j+effective];opt.zero_grad(set_to_none=True)
            for k in range(0,len(chunk),micro):
                ii=chunk[k:k+micro];x,y,h,r=batcher.build(ii)
                with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,h,r);a,b=direct_loss(mu,lxy,lrz,y,xp.batch_events(records,ii,batcher.device));loss=(a+b).sum()/len(chunk)
                sc.scale(loss).backward();tc+=a.detach().sum(0).double().cpu().numpy();tp+=b.detach().sum(0).double().cpu().numpy();seen+=len(ii)
            sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update()
        vc,vp=validation_terms(m,batcher,records,data.splits["validation"],val_batch);joint=float((vc+vp).sum());hist.append({"epoch":ep,"train_count_by_level":(tc/seen).tolist(),"train_xyz_by_level":(tp/seen).tolist(),"validation_count_by_level":vc.tolist(),"validation_xyz_by_level":vp.tolist(),"validation_joint":joint});print(ENC3D,seed,ep,joint,flush=True)
        if joint<best[0]-1e-7:best=(joint,ep,copy.deepcopy(m.state_dict()));stale=0
        else:
            stale+=1
            if stale>=patience:break
    m.load_state_dict(best[2]);return m,hist,best[1],time.perf_counter()-t0,torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20

def encoder_predictor(model,batcher,forward_batch):
    def many(ids):
        outm=[];outp=[]
        with torch.inference_mode():
            for s in range(0,len(ids),forward_batch):
                ii=ids[s:s+forward_batch];x,y,h,r=batcher.build(ii)
                with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,h,r)
                mu,p=xp.dense_prob(mu,lxy,lrz);outm.append(mu.cpu().numpy().astype(np.float64));outp.append(p.cpu().numpy())
        return np.concatenate(outm),np.concatenate(outp)
    def one(i):m,p=many([i]);return m[0],p[0]
    one.many=many;return one

def gpu_identity():
    free,total=torch.cuda.mem_get_info();p=torch.cuda.get_device_properties(0)
    return {**GPU_SMI,"python":platform.python_version(),"interpreter":os.sys.executable,"torch":torch.__version__,"torch_cuda":torch.version.cuda,"pytorch_name":torch.cuda.get_device_name(0),"pytorch_total_MiB":p.total_memory/2**20,"startup_free_MiB":free/2**20,"visible":LOCKED_UUID}

def cuda_smoke(model,batcher,i):
    model.train();x,y,h,r=batcher.build([i])
    with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,h,r);a,b=direct_loss(mu,lxy,lrz,y,xp.batch_events(batcher.records,[i],batcher.device));loss=(a+b).sum()
    loss.backward()
    if x.device.type!="cuda" or mu.device.type!="cuda" or next(model.parameters()).device.type!="cuda":raise AssertionError("CUDA smoke未在cuda:0")
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise AssertionError("CUDA smoke梯度非有限")

def benchmark_batches():
    ensure_training_gpu()
    data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=xp.build_sparse_xyz(data,ze);dev=torch.device("cuda");cache=TrueProjectionCache(data,xz,yz,w,dev);batcher=SparseXYZBatcher(data,records,ze,cache,dev);ids=list(map(int,data.splits["train"][20:84]));rows=[]
    print("PARAMS",sum(p.numel() for p in make_encoder3d(data,ze,agg,dev,42).parameters()),flush=True)
    for mode,sizes in (("inference",(1,2,4,8,16)),("training",(1,2,4,8))):
        for bs in sizes:
            try:
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();m=make_encoder3d(data,ze,agg,dev,42);opt=torch.optim.Adam(m.parameters(),.001);use=ids[:bs]
                samples=[]
                for rep in range(5):
                    t=time.perf_counter();x,y,h,r=batcher.build(use)
                    with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,h,r);a,z=direct_loss(mu,lxy,lrz,y,xp.batch_events(records,use,dev));loss=(a+z).mean()
                    if mode=="training":opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    torch.cuda.synchronize();dt=time.perf_counter()-t
                    if rep>=2:samples.append(dt)
                row={"mode":mode,"batch":bs,"median_seconds":float(np.median(samples)),"min_seconds":min(samples),"max_seconds":max(samples),"samples_per_second":bs/float(np.median(samples)),"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20};rows.append(row);print(row,flush=True);del m,opt,x,y,h,r,mu,lxy,lrz,a,z,loss
            except torch.cuda.OutOfMemoryError:
                row={"mode":mode,"batch":bs,"oom":True};rows.append(row);print(row,flush=True);torch.cuda.empty_cache();break
    return rows

def paired_rows(metrics):
    fs=[k for k in metrics[0] if k not in ("split","model","seed","level","observed_events")];out=[]
    for sp in ("validation","evaluation"):
        for seed in (42,43,44):
            for lev in (*LEVELS,"C+D"):
                a=next(r for r in metrics if r["split"]==sp and r["model"]==DIRECT and r["seed"]==seed and r["level"]==lev);b=next(r for r in metrics if r["split"]==sp and r["model"]==ENC3D and r["seed"]==seed and r["level"]==lev)
                out.append({"split":sp,"seed":seed,"level":lev,**{f"encoder3d_minus_direct_{f}":float(b[f])-float(a[f]) for f in fs}})
    return out

def summary_rows(metrics):
    fs=[k for k in metrics[0] if k not in ("split","model","seed","level","observed_events")];out=[]
    for sp in ("validation","evaluation"):
        for name in (DIRECT,ENC3D):
            for lev in (*LEVELS,"C+D"):
                z=[r for r in metrics if r["split"]==sp and r["model"]==name and r["level"]==lev];q={"split":sp,"model":name,"level":lev,"observed_events":z[0]["observed_events"]}
                for f in fs:v=[float(r[f]) for r in z];q[f+"_mean"]=np.mean(v);q[f+"_min"]=min(v);q[f+"_max"]=max(v)
                out.append(q)
    return out

def old_metric_check(rows,rtol=1e-6,atol=1e-8):
    old=list(csv.DictReader((OLD/"metrics_by_level.csv").open(encoding="utf-8-sig")));old={(r["split"],int(r["seed"]),r["level"]):r for r in old if r["model"]==DIRECT};mx=0.
    for r in rows:
        if r["model"]!=DIRECT:continue
        q=old[(r["split"],int(r["seed"]),r["level"])]
        for f in r:
            if f in ("split","model","seed","level"):continue
            d=abs(float(r[f])-float(q[f]));mx=max(mx,d)
            if not np.isclose(float(r[f]),float(q[f]),rtol=rtol,atol=atol):raise AssertionError(f"direct旧指标不一致 {r['split']}/{r['seed']}/{r['level']}/{f}")
    return mx

def fair_benchmark(data,cache,batcher,records,ze,agg):
    ids=list(map(int,data.splits["validation"][:32]));rows=[];dev=batcher.device
    for name in (DIRECT,ENC3D):
        for mode,batches in (("inference",(1,4,32) if name==DIRECT else (1,4)),("training_effective32",(32,))):
            for bs in batches:
                seed_all(123);m=xp.make_model(data,ze,agg,dev) if name==DIRECT else make_encoder3d(data,ze,agg,dev);opt=torch.optim.Adam(m.parameters(),.001);micro=(bs if mode=="inference" else (32 if name==DIRECT else 4));times=[];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                for rep in range(5):
                    t=time.perf_counter();opt.zero_grad(set_to_none=True)
                    for j in range(0,bs,micro):
                        ii=ids[j:j+micro]
                        if name==DIRECT:
                            x,a,z,y,h,r=xp.sequences(cache,ii)
                            with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r);parts=xp.loss_components(mu,lxy,lrz,y,xp.batch_events(records,ii,dev));loss=(parts["count"]+parts["xyz"]).sum()/bs
                        else:
                            x,y,h,r=batcher.build(ii)
                            with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,h,r);c,p=direct_loss(mu,lxy,lrz,y,xp.batch_events(records,ii,dev));loss=(c+p).sum()/bs
                        if mode!="inference":loss.backward()
                    if mode!="inference":opt.step()
                    torch.cuda.synchronize();dt=time.perf_counter()-t
                    if rep>=2:times.append(dt)
                rows.append({"model":name,"mode":mode,"batch":bs,"median_seconds":np.median(times),"min_seconds":min(times),"max_seconds":max(times),"samples_per_second":bs/np.median(times),"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20,"includes_feature_build_and_transfer":True});del m,opt
    return rows

def performance_plot(perf,params):
    configure_plot_font();inf={(r["model"],r["batch"]):r for r in perf if r["mode"]=="inference"};train={r["model"]:r for r in perf if r["mode"]=="training_effective32"};fig,axs=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    names=(DIRECT,ENC3D);labels=[CN[x] for x in names];axs[0].bar(labels,[5092,params]);axs[0].set_title("参数量")
    x=np.arange(2);w=.36;axs[1].bar(x-w/2,[inf[(n,1)]["samples_per_second"] for n in names],w,label="batch=1");axs[1].bar(x+w/2,[inf[(n,4)]["samples_per_second"] for n in names],w,label="共同batch=4");axs[1].set_xticks(x,labels);axs[1].set_title("端到端推理吞吐（样本/秒）");axs[1].legend()
    axs[2].bar(x-w/2,[train[n]["peak_allocated_MiB"] for n in names],w,label="allocated");axs[2].bar(x+w/2,[train[n]["peak_reserved_MiB"] for n in names],w,label="reserved");axs[2].set_xticks(x,labels);axs[2].set_title("有效batch=32训练峰值显存（MiB）");axs[2].legend()
    for ax in axs:ax.grid(axis="y",alpha=.2)
    fig.savefig(OUT/"精度成本与显存对比.png",dpi=170);plt.close(fig)

def legacy_volume_selection(p,volume):
    ids=np.flatnonzero(volume>0);order=ids[np.argsort(-(p.flat[ids]/volume.flat[ids]),kind="stable")];cum=np.cumsum(volume.flat[order]);total=volume.sum();out={}
    for b in BUDGETS:
        take=order[:np.searchsorted(cum,b*total,side="left")+1];m=np.zeros(volume.size,bool);m[take]=1;out[b]=(m.reshape(volume.shape),float(volume.flat[take].sum()/total))
    return out

def case_metric_signature(data,records,volume,i,mu,p3,cached):
    out=[]
    for gi,(rate,p) in enumerate(xp.probability_groups(mu,p3)):
        levels=(gi,) if gi<4 else (2,3);ev=xp.event_arrays(records,i,levels);pxy=p.sum(0);rz=np.divide(p,pxy[None],out=np.zeros_like(p),where=pxy[None]>0)
        vs=xp.volume_selection(p,volume) if cached else legacy_volume_selection(p,volume);xs=xp.area_selection(pxy,data.areas) if cached else {b:xp.mask_for(pxy,data.areas,b) for b in BUDGETS}
        out.append({"group":LEVELS[gi] if gi<4 else "C+D","events":sum(e[4] for e in ev),"rate":rate,"xyz_nll":sum(-e[4]*np.log(max(p[e[1],e[2],e[3]],1e-300)) for e in ev),"xy_nll":sum(-e[4]*np.log(max(pxy[e[2],e[3]],1e-300)) for e in ev),"height_nll":sum(-e[4]*np.log(max(rz[e[1],e[2],e[3]],1e-300)) for e in ev),**{f"volume_hits_{b}":sum(e[4] for e in ev if vs[b][0][e[1],e[2],e[3]]) for b in BUDGETS},**{f"xy_hits_{b}":sum(e[4] for e in ev if xs[b][0][e[2],e[3]]) for b in BUDGETS},**{f"actual_volume_{b}":vs[b][1] for b in BUDGETS},**{f"actual_area_{b}":xs[b][1] for b in BUDGETS}})
    return out

def metric_kernel(data,volume,mus,ps):
    # 测速只覆盖概率图归一后的指标阶段：五组XY/XYZ密度排序和全部预算掩膜。
    checksum=0.
    for mu,p3 in zip(mus,ps):
        for rate,p in xp.probability_groups(mu,p3):
            vs=xp.volume_selection(p,volume);xs=xp.area_selection(p.sum(0),data.areas);checksum+=rate+sum(v[1] for v in vs.values())+sum(v[1] for v in xs.values())
    return checksum

class GpuSampler:
    def __init__(self):self.stop=threading.Event();self.rows=[];self.thread=None
    def start(self):
        def loop():
            while not self.stop.is_set():
                try:
                    s=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,power.draw","--format=csv,noheader,nounits"],text=True,encoding="utf8").splitlines()[0];self.rows.append(tuple(float(x.strip()) for x in s.split(",")))
                except Exception:pass
                self.stop.wait(.2)
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()
    def finish(self):
        self.stop.set();self.thread.join();a=np.asarray(self.rows) if self.rows else np.zeros((1,3));return {"gpu_samples":len(self.rows),"gpu_utilization_mean_pct":a[:,0].mean(),"gpu_utilization_max_pct":a[:,0].max(),"gpu_memory_mean_MiB":a[:,1].mean(),"gpu_memory_max_MiB":a[:,1].max(),"gpu_power_mean_W":a[:,2].mean(),"gpu_power_max_W":a[:,2].max()}

def staged_performance(data,cache,batcher,records,ze,agg,volume):
    dev=batcher.device;pool=[int(i) for i in data.splits["validation"] if records[int(i)]];rows=[]
    for name in (DIRECT,ENC3D):
        m=xp.make_model(data,ze,agg,dev) if name==DIRECT else make_encoder3d(data,ze,agg,dev);m.load_state_dict(torch.load((OLD if name==DIRECT else OUT)/f"{name}_seed42.pt",map_location=dev)["state_dict"]);m.eval()
        for bs in (1,4):
            ids=pool[:bs]
            def build():return xp.sequences(cache,ids) if name==DIRECT else batcher.build(ids)
            def forward(inp):
                with torch.cuda.amp.autocast(True):
                    if name==DIRECT:x,a,z,y,h,r=inp;mu,lxy,lrz=m(x,a,z,h,r)
                    else:x,y,h,r=inp;mu,lxy,lrz=m(x,h,r)
                return xp.dense_prob(mu,lxy,lrz)
            with torch.inference_mode():
                for _ in range(3):inp=build();forward(inp);torch.cuda.synchronize()
                parts={k:[] for k in ("input_construction_ms","forward_gpu_ms","output_transfer_ms","metric_cpu_ms","end_to_end_ms")};sampler=GpuSampler();sampler.start();torch.cuda.reset_peak_memory_stats()
                for _ in range(5):
                    t0=time.perf_counter();inp=build();torch.cuda.synchronize();t1=time.perf_counter();mu,p=forward(inp);torch.cuda.synchronize();t2=time.perf_counter();mn=mu.cpu().numpy().astype(np.float64);pn=p.cpu().numpy();torch.cuda.synchronize();t3=time.perf_counter();metric_kernel(data,volume,mn,pn);t4=time.perf_counter()
                    for k,v in zip(parts,(t1-t0,t2-t1,t3-t2,t4-t3,t4-t0)):parts[k].append(v*1000)
                util=sampler.finish()
            row={"model":name,"batch":bs,"repetitions":5,"warmup_repetitions":3,"eval_mode":True,"inference_mode":True,"cuda_synchronize_each_stage":True,"probability_transfer_gpu_to_cpu_once":True,"metric_cached_sort":True,**{k:float(np.median(v)) for k,v in parts.items()},"samples_per_second_end_to_end":1000*bs/np.median(parts["end_to_end_ms"]),"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20,**util};rows.append(row)
        del m
    return rows

def optimized_performance_plot(rows,params):
    configure_plot_font();q={(r["model"],int(r["batch"])):r for r in rows};names=(DIRECT,ENC3D);labels=[CN[n] for n in names];fig,axs=plt.subplots(1,4,figsize=(18,4),layout="constrained");axs[0].bar(labels,[5092,params]);axs[0].set_title("参数量")
    stages=(("input_construction_ms","输入构造"),("forward_gpu_ms","GPU前向"),("output_transfer_ms","单次回传"),("metric_cpu_ms","缓存指标"));x=np.arange(2);bottom=np.zeros(2)
    for key,label in stages:v=[q[(n,4)][key] for n in names];axs[1].bar(x,v,bottom=bottom,label=label);bottom+=v
    axs[1].set_xticks(x,labels);axs[1].set_title("共同batch=4分阶段耗时（ms）");axs[1].legend(fontsize=7);axs[2].bar(labels,[q[(n,4)]["samples_per_second_end_to_end"] for n in names]);axs[2].set_title("端到端吞吐（样本/秒）");axs[3].bar(x-.18,[q[(n,4)]["gpu_utilization_mean_pct"] for n in names],.36,label="平均");axs[3].bar(x+.18,[q[(n,4)]["gpu_utilization_max_pct"] for n in names],.36,label="最大");axs[3].set_xticks(x,labels);axs[3].set_title("实测GPU利用率（%）");axs[3].legend()
    for ax in axs:ax.grid(axis="y",alpha=.2)
    fig.savefig(OUT/"精度成本与显存对比.png",dpi=170);plt.close(fig)

def performance_only():
    ensure_training_gpu()
    protected=("metrics_by_level.csv","daily_predictions.csv","metrics_by_production.csv","seed_summary.csv","paired_differences.csv","D_events.csv");before={f:sha256(OUT/f) for f in protected};data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=xp.build_sparse_xyz(data,ze);dev=torch.device("cuda");cache=TrueProjectionCache(data,xz,yz,w,dev);batcher=SparseXYZBatcher(data,records,ze,cache,dev);volume=np.diff(ze)[:,None,None]*data.areas[None];audit=[]
    for name in (DIRECT,ENC3D):
        m=xp.make_model(data,ze,agg,dev) if name==DIRECT else make_encoder3d(data,ze,agg,dev);m.load_state_dict(torch.load((OLD if name==DIRECT else OUT)/f"{name}_seed42.pt",map_location=dev)["state_dict"]);m.eval();pred=xp.neural_predictor(m,cache,records,dev) if name==DIRECT else encoder_predictor(m,batcher,4)
        for day in CASE_DATES:
            i=int(np.where(data.days==day)[0][0]);mu,p=pred(i);old=case_metric_signature(data,records,volume,i,mu,p,False);new=case_metric_signature(data,records,volume,i,mu,p,True)
            for a,b in zip(old,new):
                if a.keys()!=b.keys():raise AssertionError("固定案例字段不一致")
                for k in a:
                    if isinstance(a[k],str):assert a[k]==b[k]
                    else:np.testing.assert_allclose(a[k],b[k],rtol=0,atol=0)
            audit.append({"model":name,"date":day,"groups":len(old),"fields_per_group":len(old[0]),"exact_match":True})
        del m,pred
    rows=staged_performance(data,cache,batcher,records,ze,agg,volume);write(OUT/"performance_benchmark.csv",rows);(OUT/"evaluation_cache_equivalence.json").write_text(json.dumps({"fixed_dates":list(CASE_DATES),"checks":audit,"all_exact":True,"definition":"稳定概率密度降序；达到预算后整格纳入；XY/XYZ每张图一次排序派生全部预算"},ensure_ascii=False,indent=2),encoding="utf8");params=sum(p.numel() for p in make_encoder3d(data,ze,agg,dev).parameters());optimized_performance_plot(rows,params)
    cfg=json.loads((OUT/"run_config_and_history.json").read_text(encoding="utf8"));cfg["evaluation_optimization"]={"full_evaluation_rerun":False,"single_stable_sort_per_probability_map":True,"D_event_masks_reused":True,"gpu_to_cpu_probability_transfer_once":True,"fixed_case_exact_equivalence":True,"protected_result_sha256":before};cfg["performance_benchmark"]={"models":[DIRECT,ENC3D],"batches":[1,4],"warmup":3,"repetitions":5,"eval":True,"inference_mode":True,"cuda_synchronized_stages":["input_construction","forward","output_transfer"],"cpu_stage":"cached_metric_computation","gpu_sampling_interval_seconds":.2,"gpu":gpu_identity()};(OUT/"run_config_and_history.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf8")
    text=(OUT/"README_中文.md").read_text(encoding="utf8");mark="\n## 评价缓存与公平测速补充\n";text=text.split(mark)[0]+mark+"\n- 全期评价结果未重跑；六个核心结果表在优化前后SHA256逐项保持一致。\n- 固定三个案例、两种编码器、A/B/C/D/C+D的NLL、XY/体积预算命中及实际整格面积/体积分数与旧实现精确一致。\n- 每张XY或XYZ概率图仅做一次CPU稳定密度排序，再派生1/2.5/5/10/20%全部预算；D来源行复用当日D掩膜。概率张量从GPU回CPU一次。\n- 公平测速对两模型均使用`eval()`、`inference_mode()`、3次预热、逐阶段CUDA同步和共同batch=1/4；分别记录输入构造、GPU前向、单次输出回传、CPU缓存指标计算和端到端耗时。GPU利用率由RTX 4080 SUPER每0.2秒实际采样，非理论值。\n";(OUT/"README_中文.md").write_text(text,encoding="utf8");after={f:sha256(OUT/f) for f in protected};assert before==after,"性能路径修改了全期结果";files=sorted(p for p in OUT.iterdir() if p.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("\n".join(f"{sha256(p)}  {p.name}" for p in files)+"\n",encoding="utf8");print("performance_only_completed",flush=True)

def case_plots(data,records,ze,predictors):
    configure_thesis_style();store={};mx=[0.,0.,0.]
    for day in CASE_DATES:
        i=int(np.where(data.days==day)[0][0]);store[i]={}
        for name,pred in predictors.items():
            mu,p=pred(i);lam=mu[:,None,None,None]*p;cd=lam[2]+lam[3];q=(cd.sum(0),cd.sum(1),cd.sum(2));store[i][name]=q
            for k in range(3):mx[k]=max(mx[k],float(q[k].max()))
    for i,methods in store.items():
        fig,axs=plt.subplots(3,3,figsize=(16,11),layout="constrained");ims={}
        for col,name in enumerate((KDE,DIRECT,ENC3D)):
            xy,xz,yz=methods[name];ims[0]=axs[0,col].pcolormesh(data.x_edges,data.y_edges,np.ma.masked_where(data.areas<=0,xy),vmin=0,vmax=mx[0],cmap=PREDICTION_CMAP);ims[1]=axs[1,col].pcolormesh(data.x_edges,ze,xz,vmin=0,vmax=mx[1],cmap=PREDICTION_CMAP);ims[2]=axs[2,col].pcolormesh(data.y_edges,ze,yz,vmin=0,vmax=mx[2],cmap=PREDICTION_CMAP);axs[0,col].set_title(CN[name])
            for g,color,marker in ((2,"cyan","o"),(3,"lime","x")):
                ev=[e for e in records[i] if e[0]==g]
                if not ev:continue
                xs=[(data.x_edges[x]+data.x_edges[x+1])/2 for _,z,y,x,n,s in ev];ys=[(data.y_edges[y]+data.y_edges[y+1])/2 for _,z,y,x,n,s in ev];zs=[(ze[z]+ze[z+1])/2 for _,z,y,x,n,s in ev]
                kw={"s":24,"c":color,"marker":marker,"label":LEVELS[g]};axs[0,col].scatter(xs,ys,**kw);axs[1,col].scatter(xs,zs,**kw);axs[2,col].scatter(ys,zs,**kw)
        for row,label in enumerate(("XY投影期望次数","XZ投影期望次数","YZ投影期望次数")):fig.colorbar(ims[row],ax=axs[row,:],label=label)
        axs[0,0].legend();fig.suptitle(f"{data.days[i]}｜C+D预测三投影；C青圈、D绿叉；A/B事件不显示\n同一投影跨三方法和三日期统一色标；使用原始事件映射，不暗示5m定位精度");fig.savefig(OUT/f"case_{data.days[i]}_三投影.png",dpi=170);plt.close(fig)

def finalize(data,xz,yz,ze,w,agg,records,cache,batcher,prep,params):
    volume=np.diff(ze)[:,None,None]*data.areas[None];mean=xp.kde_train_mean(data,records,(4,len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1));metrics=[];daily=[];prod=[];drows=[];predictors={};t_eval=time.perf_counter()
    for name in (DIRECT,ENC3D):
        for seed in (42,43,44):
            if name==DIRECT:
                m=xp.make_model(data,ze,agg,batcher.device);m.load_state_dict(torch.load(OLD/f"{DIRECT}_seed{seed}.pt",map_location=batcher.device)["state_dict"]);pred=xp.neural_predictor(m,cache,records,batcher.device)
            else:
                m=make_encoder3d(data,ze,agg,batcher.device);m.load_state_dict(torch.load(OUT/f"{ENC3D}_seed{seed}.pt",map_location=batcher.device)["state_dict"]);pred=encoder_predictor(m,batcher,4)
            if seed==42:predictors[name]=pred
            for sp in ("validation","evaluation"):a,b,c,d=xp.evaluate_stream(data,records,volume,sp,name,seed,pred);metrics+=a;daily+=b;prod+=c;drows+=d
            if seed!=42:del m,pred
    kpred=lambda i:(cache.base[i].float().cpu().numpy().astype(np.float64),xp.kde_probability(data,records,i,mean,volume,10))
    for sp in ("validation","evaluation"):a,b,c,d=xp.evaluate_stream(data,records,volume,sp,KDE,"baseline",kpred);metrics+=a;daily+=b;prod+=c;drows+=d
    predictors[KDE]=kpred;eval_sec=time.perf_counter()-t_eval;mx=old_metric_check(metrics);summ=summary_rows([r for r in metrics if r["model"] in (DIRECT,ENC3D)]);pair=paired_rows(metrics);perf=fair_benchmark(data,cache,batcher,records,ze,agg)
    write(OUT/"metrics_by_level.csv",metrics);write(OUT/"daily_predictions.csv",daily);write(OUT/"metrics_by_production.csv",prod);write(OUT/"seed_summary.csv",summ);write(OUT/"paired_differences.csv",pair);write(OUT/"D_events.csv",drows);write(OUT/"performance_benchmark.csv",perf)
    old_names,old_cn,old_out=xp.NAMES,xp.CN.copy(),xp.OUT;xp.NAMES=(DIRECT,ENC3D);xp.CN.update(CN);xp.OUT=OUT;xp.plots(metrics,daily,drows);xp.NAMES,xp.CN,xp.OUT=old_names,old_cn,old_out;performance_plot(perf,params);case_plots(data,records,ze,predictors)
    lk={(r["split"],r["model"],r["level"]):r for r in summ};focus=[r for r in pair if r["level"] in ("C","C+D")];xyz=np.mean([r["encoder3d_minus_direct_xyz_position_nll_per_event"] for r in focus]);cost={r["model"]:r for r in perf if r["mode"]=="inference" and r["batch"]==4};lines=["# 二维多投影编码 vs 三维体素编码","","> **pending-data**：监测完整性和定位精度未知；后期仅为历史评价；几何一致性不等于岩层力学正确性。","","B为单层ConvLSTM3D编码＋与A相同的结构化三维解码器，不代表所有三维网络或不受限三维解码器。","","## 重点结果","","|时期|能级|方法|XYZ NLL|XY NLL|条件高度NLL|5%体积覆盖|10%体积覆盖|","|---|---|---|---:|---:|---:|---:|---:|"]
    for sp in ("validation","evaluation"):
        for lev in ("C","C+D"):
            for name in (DIRECT,ENC3D):
                r=lk[(sp,name,lev)];lines.append(f"|{'验证' if sp=='validation' else '后期历史'}|{lev}|{CN[name]}|{r['xyz_position_nll_per_event_mean']:.4f}|{r['xy_position_nll_per_event_mean']:.4f}|{r['conditional_height_nll_per_event_mean']:.4f}|{r['volume_coverage_5pct_mean']:.4f}|{r['volume_coverage_10pct_mean']:.4f}|")
    verdict="预测改善但计算成本提高" if xyz<0 and cost[ENC3D]["samples_per_second"]<cost[DIRECT]["samples_per_second"] else ("成本降低但精度有代价" if xyz>0 and cost[ENC3D]["samples_per_second"]>cost[DIRECT]["samples_per_second"] else "未显示稳定的综合优势")
    lines += ["","## 结论","",f"预设C/C+D、验证/后期、三种子重点项中，B减A的平均XYZ NLL为 {xyz:+.5f}。综合精度与成本，本轮归类为：**{verdict}**。逐种子和全部预算见配对表，不以单一种子或10条D事件决定总体。",f"A重推与旧表最大绝对差 {mx:.3g}（rtol=1e-6, atol=1e-8）。",f"共同batch=4端到端吞吐：A {cost[DIRECT]['samples_per_second']:.2f}、B {cost[ENC3D]['samples_per_second']:.2f} 样本/秒；完整性能明细含延迟、训练步骤及allocated/reserved显存。","","固定三维KDE沿用XY=80m、Z=10m，不重新搜索。B的高斯辅助高度分配仅用于输入公平性，不赋予真实高度或岩层含义。5m输出格不等于5m定位精度。"]
    (OUT/"README_中文.md").write_text("\n".join(lines),encoding="utf8")
    runs={f"{ENC3D}_seed{s}":{k:v for k,v in torch.load(OUT/f"{ENC3D}_seed{s}.pt",map_location="cpu").items() if k!="state_dict"} for s in (42,43,44)};cfg={"command":f"{os.sys.executable} yuce/model_comparison/run_fouryear_encoder3d_comparison.py","pending_data":"监测目录事件；后期历史评价","gpu":gpu_identity(),"source_sha256":data.metadata["source_sha256"],"parameter_count":{"direct_xyz":5092,ENC3D:params},"training":{"seeds":[42,43,44],"epochs":50,"patience":8,"lr":.001,"effective_batch":32,"microbatch":4,"validation_batch":4,"forward_batch":4},"preprocess_seconds":prep,"final_evaluation_seconds":eval_sec,"old_metric_check":{"rtol":1e-6,"atol":1e-8,"max_absolute_difference":mx},"runs":runs};(OUT/"run_config_and_history.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf8");files=sorted(p for p in OUT.iterdir() if p.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("\n".join(f"{sha256(p)}  {p.name}" for p in files)+"\n",encoding="utf8");print("finalized",OUT,flush=True)

def run():
    ensure_training_gpu()
    OUT.mkdir(exist_ok=True);print("GPU",gpu_identity(),flush=True);t0=time.perf_counter();data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=xp.build_sparse_xyz(data,ze);xp.verify_sparse(data,records,xz,yz,ze);dev=torch.device("cuda");cache=TrueProjectionCache(data,xz,yz,w,dev);batcher=SparseXYZBatcher(data,records,ze,cache,dev);prep=time.perf_counter()-t0
    params=sum(p.numel() for p in make_encoder3d(data,ze,agg,dev,42).parameters());print("encoder3d_params",params,"preprocess_seconds",prep,flush=True)
    for seed in (42,43,44):
        cp=OUT/f"{ENC3D}_seed{seed}.pt"
        if cp.exists() and "history" in torch.load(cp,map_location="cpu"):
            print("checkpoint_ready",cp.name,flush=True);continue
        m,h,ep,sec,alloc,res=train_one(data,batcher,records,ze,agg,seed,50,8,32,4,4,.001)
        torch.save({"state_dict":m.state_dict(),"model":ENC3D,"seed":seed,"selected_epoch":ep,"elapsed_seconds":sec,"peak_allocated_MiB":alloc,"peak_reserved_MiB":res,"history":h,"parameter_count":params,"preprocess_seconds":prep},cp);print("checkpoint_ready",cp.name,"selected",ep,flush=True);del m
    print("training_complete",OUT,flush=True);finalize(data,xz,yz,ze,w,agg,records,cache,batcher,prep,params)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--benchmark",action="store_true");p.add_argument("--performance-only",action="store_true");a=p.parse_args();performance_only() if a.performance_only else (benchmark_batches() if a.benchmark else run())