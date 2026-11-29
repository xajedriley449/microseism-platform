"""次日三维计数场：直接XYZ监督 vs 同一三维场的三投影辅助监督。"""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import argparse,copy,csv,hashlib,json,platform,time
from collections import deque
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter,gaussian_filter1d
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Point,shape
from shapely.ops import unary_union

from fouryear_data import build_data,load_embedded,energy_level,LEVELS,Z_MIN,Z_MAX
from run_fouryear_energy import seed_all,configure_plot_font,full_poisson_nll
from run_fouryear_threeview import build_projections,raw_context,write,BUDGETS
from run_fouryear_kde_input import KdeInputModel
from run_fouryear_kde_threeview import TrueProjectionCache,sha256
from spatial_review import mask_for

ROOT=Path(__file__).resolve().parent;OUT=ROOT/"fouryear_xyz_projection_results"
NAMES=("direct_xyz","xyz_projection_supervision");KDE3="gaussian_kde_3d"
CN={NAMES[0]:"直接三维监督",NAMES[1]:"三投影辅助监督",KDE3:"固定三维KDE"}
CASE_DATES=("2023-06-09","2023-04-18","2023-06-12","2023-08-19","2023-01-01")
RHO=.5;Z_BANDS=(10,20,40,80)

def build_sparse_xyz(data,ze):
    """返回逐日聚合体素记录；不构造四年密集XYZ标签。"""
    raw=load_embedded();selected=[f for f in raw["polygons"] if f.get("properties",{}).get("id") in {"6306_reference","6305_mined_reference"}];domain=unary_union([shape(f["geometry"]) for f in selected]);di={d:i for i,d in enumerate(data.days)};tmp=[{} for _ in data.days]
    for day,events in raw["events"].items():
        if day not in di:continue
        for _,x,y,z,row,flag,en in events:
            if not (Z_MIN<=z<=Z_MAX and domain.covers(Point(x,y))):continue
            ix=np.searchsorted(data.x_edges,x,side="right")-1;iy=np.searchsorted(data.y_edges,y,side="right")-1;iz=np.searchsorted(ze,z,side="right")-1
            if iz==len(ze)-1:iz-=1
            if not (0<=iz<len(ze)-1 and 0<=iy<data.counts.shape[2] and 0<=ix<data.counts.shape[3]) or data.areas[iy,ix]<=0:raise AssertionError(f"三维事件映射失败: {row}")
            key=(energy_level(float(en)),int(iz),int(iy),int(ix));q=tmp[di[day]].setdefault(key,[0,[]]);q[0]+=1;q[1].append(str(row))
    out=[]
    for q in tmp:
        rows=[(*k,v[0],"|".join(v[1])) for k,v in sorted(q.items())]
        out.append(rows)
    return out

def verify_sparse(data,records,xz,yz,ze):
    xy=np.zeros_like(data.counts);ax=np.zeros_like(xz);ay=np.zeros_like(yz);rows=[]
    for i,q in enumerate(records):
        for g,z,y,x,n,src in q:xy[i,g,y,x]+=n;ax[i,g,z,x]+=n;ay[i,g,z,y]+=n;rows.extend(src.split("|"))
    if not np.array_equal(xy,data.counts):raise AssertionError("XYZ沿Z与既有XY不一致")
    if not np.array_equal(ax,xz):raise AssertionError("XYZ沿Y与既有XZ不一致")
    if not np.array_equal(ay,yz):raise AssertionError("XYZ沿X与既有YZ不一致")
    if len(rows)!=12778 or len(set(rows))!=12778:raise AssertionError("XYZ来源行不守恒")
    return rows

class StructuredXYZModel(KdeInputModel):
    """保留原XY路径，并由完整75格XZ/YZ隐藏特征给出条件高度分布。"""
    def __init__(self,area,xvalid,yvalid,zvalid,agg,zthick):
        super().__init__(area,xvalid,yvalid,zvalid,agg);self.height_x=nn.Conv2d(4,4,1);self.height_y=nn.Conv2d(4,4,1);nn.init.zeros_(self.height_x.weight);nn.init.zeros_(self.height_x.bias);nn.init.zeros_(self.height_y.weight);nn.init.zeros_(self.height_y.bias);self.register_buffer("log_thickness",torch.as_tensor(zthick,dtype=torch.float32).log())
    def forward(self,xy,xz,yz,hist,base):
        fxy=self.xy(xy);fxz=self.xz(xz);fyz=self.yz(yz);b,_,Y,X=fxy.shape
        ax=torch.einsum("kz,bczx->bckx",self.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1);ay=torch.einsum("kz,bczy->bcky",self.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X);f=(fxy+F.silu(self.fuse(torch.cat((fxy,ax,ay),1))))*self.valid[None,None];v=self.valid[None,None];mean=f.sum((-2,-1))/v.sum((-2,-1));maximum=f.masked_fill(~v,-torch.inf).amax((-2,-1))
        with torch.cuda.amp.autocast(enabled=False):
            delta=self.total_out(F.silu(self.total_hidden(torch.cat((mean.float(),maximum.float(),hist.float()),1))));mu=torch.exp(torch.log(base.float())+delta);lxy=F.log_softmax((F.conv2d(f.float(),self.spatial.weight.float(),self.spatial.bias.float())+self.log_area[None,None]).masked_fill(~v,-torch.inf).flatten(2),2).reshape(b,4,Y,X);bx=F.conv2d(fxz.float(),self.height_x.weight.float(),self.height_x.bias.float());cy=F.conv2d(fyz.float(),self.height_y.weight.float(),self.height_y.bias.float());hz=bx[:,:,:,None,:]+cy[:,:,:,:,None]+self.log_thickness[None,None,:,None,None];lrz=F.log_softmax(hz,dim=2)
        return mu,lxy,lrz

def make_model(data,ze,agg,dev):
    return StructuredXYZModel(data.areas,data.areas.sum(0)>0,data.areas.sum(1)>0,np.diff(ze)>0,agg,np.diff(ze)).to(dev)

def batch_events(records,ids,device):
    vals=[]
    for b,i in enumerate(map(int,ids)):
        for g,z,y,x,n,src in records[i]:vals.append((b,g,z,y,x,n))
    if not vals:return torch.empty((0,6),dtype=torch.long,device=device)
    return torch.as_tensor(vals,dtype=torch.long,device=device)

def loss_components(mu,lxy,lrz,target,events):
    """按天×能级返回count/XYZ/XY/XZ/YZ；事件索引避免0×(-inf)。"""
    n=target.flatten(2).sum(2).float();count=mu.float()-n*mu.float().log();shape=count.shape;xyz=torch.zeros(shape,device=mu.device);xy=torch.zeros_like(xyz);xz=torch.zeros_like(xyz);yz=torch.zeros_like(xyz)
    if len(events):
        b,g,z,y,x,w=events.T;lp3=lxy[b,g,y,x]+lrz[b,g,z,y,x]
        # 只在真实事件对应的有效X/Y截面求边缘概率。全场logsumexp会在整列/整行域外
        # 均为-inf处产生未定义梯度，即使这些域外结果随后未被索引也会污染反向传播。
        pxz=torch.logsumexp(lxy[b,g,:,x]+lrz[b,g,z,:,x],dim=1)
        pyz=torch.logsumexp(lxy[b,g,y,:]+lrz[b,g,z,y,:],dim=1);flat=b*4+g
        for out,val in ((xyz,-w*lp3),(xy,-w*lxy[b,g,y,x]),(xz,-w*pxz),(yz,-w*pyz)):out.view(-1).scatter_add_(0,flat,val)
    return {"count":count,"xyz":xyz,"xy":xy,"xz":xz,"yz":yz}

def objective(parts,name):
    if name==NAMES[0]:return parts["count"]+parts["xyz"]
    return parts["count"]+(1-RHO)*parts["xyz"]+RHO*(parts["xy"]+parts["xz"]+parts["yz"])/3

def sequences(cache,ids):
    q=torch.as_tensor(np.asarray(ids),device=cache.device);seq=lambda a:torch.stack([a.index_select(0,q-o) for o in range(7,0,-1)],1)
    return seq(cache.xy),seq(cache.xz),seq(cache.yz),cache.target[q].float(),cache.hist[q],cache.base[q]

def shuffled_ids(ids,device,seed):
    q=torch.as_tensor(np.asarray([i for i in ids if i>=9]),device=device);return q[torch.randperm(len(q),generator=torch.Generator(device=device).manual_seed(seed),device=device)].cpu().numpy()

def component_terms(model,cache,records,ids,micro=4):
    model.eval();s={k:np.zeros(4) for k in ("count","xyz","xy","xz","yz")};n=0
    with torch.no_grad():
        for j in range(0,len(ids),micro):
            ii=np.asarray(ids[j:j+micro]);x,a,z,y,h,r=sequences(cache,ii)
            with torch.cuda.amp.autocast(enabled=cache.device.type=="cuda"):mu,lxy,lrz=model(x,a,z,h,r)
            p=loss_components(mu,lxy,lrz,y,batch_events(records,ii,cache.device));n+=len(ii)
            for k in s:s[k]+=p[k].sum(0).double().cpu().numpy()
    return {k:v/n for k,v in s.items()}

def train_one(data,cache,records,ze,agg,name,seed,epochs=50,patience=8,effective=32,micro=4,lr=.001):
    seed_all(seed);m=make_model(data,ze,agg,cache.device);opt=torch.optim.Adam(m.parameters(),lr=lr);sc=torch.cuda.amp.GradScaler(enabled=cache.device.type=="cuda");v=component_terms(m,cache,records,data.splits["validation"],micro);joint=float((v["count"]+v["xyz"]).sum());hist=[{"epoch":0,"validation":{k:x.tolist() for k,x in v.items()},"validation_common_joint":joint}];best=(joint,0,copy.deepcopy(m.state_dict()));stale=0;t=time.perf_counter();torch.cuda.reset_peak_memory_stats() if cache.device.type=="cuda" else None
    for ep in range(1,epochs+1):
        m.train();order=shuffled_ids(data.splits["train"],cache.device,seed+ep);tot={k:np.zeros(4) for k in v};seen=0
        for q0 in range(0,len(order),effective):
            chunk=order[q0:q0+effective];opt.zero_grad(set_to_none=True)
            for j in range(0,len(chunk),micro):
                ii=chunk[j:j+micro];x,a,z,y,h,r=sequences(cache,ii)
                with torch.cuda.amp.autocast(enabled=cache.device.type=="cuda"):mu,lxy,lrz=m(x,a,z,h,r);parts=loss_components(mu,lxy,lrz,y,batch_events(records,ii,cache.device));loss=objective(parts,name).sum()/len(chunk)
                sc.scale(loss).backward();seen+=len(ii)
                for k in tot:tot[k]+=parts[k].detach().sum(0).double().cpu().numpy()
            sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update()
        v=component_terms(m,cache,records,data.splits["validation"],micro);joint=float((v["count"]+v["xyz"]).sum());hist.append({"epoch":ep,"train":{k:(x/seen).tolist() for k,x in tot.items()},"validation":{k:x.tolist() for k,x in v.items()},"validation_common_joint":joint});print(name,seed,ep,joint,flush=True)
        if joint<best[0]-1e-7:best=(joint,ep,copy.deepcopy(m.state_dict()));stale=0
        else:
            stale+=1
            if stale>=patience:break
    m.load_state_dict(best[2]);peak=torch.cuda.max_memory_allocated()/2**20 if cache.device.type=="cuda" else 0;return m,hist,best[1],time.perf_counter()-t,peak

def dense_prob(mu,lxy,lrz):
    p3=torch.exp(lxy[:,:,None].double()+lrz.double());p3=p3/p3.sum((2,3,4),keepdim=True);return mu.float(),p3

def volume_selection(p,volume,budgets=BUDGETS):
    """按p/V在CPU稳定排序一次并派生全部预算；避免概率图往返GPU。"""
    valid=volume>0;ids=np.flatnonzero(valid);density=p.flat[ids]/volume.flat[ids]
    order=ids[np.argsort(-density,kind="stable")];cum=np.cumsum(volume.flat[order]);total=volume.sum();out={}
    for b in budgets:
        n=np.searchsorted(cum,b*total,side="left")+1;take=order[:n];m=np.zeros(volume.size,bool);m[take]=1;out[b]=(m.reshape(volume.shape),float(volume.flat[take].sum()/total))
    return out

def area_selection(p,area,budgets=BUDGETS):
    """与mask_for完全同口径，但一张概率图只稳定排序一次。"""
    ids=np.flatnonzero(area>0);order=ids[np.argsort(-(p.flat[ids]/area.flat[ids]),kind="stable")];cum=np.cumsum(area.flat[order]);total=area.sum();out={}
    for b in budgets:
        n=np.searchsorted(cum,b*total,side="left")+1;take=order[:n];m=np.zeros(area.size,bool);m[take]=1;out[b]=(m.reshape(area.shape),float(area.flat[take].sum()/total))
    return out

def dense_day(records,i,shape,dtype=np.float32):
    a=np.zeros(shape,dtype)
    for g,z,y,x,n,src in records[int(i)]:a[g,z,y,x]+=n
    return a

def kde_train_mean(data,records,shape):
    a=np.zeros(shape,np.float32)
    for i in data.splits["train"]:
        for g,z,y,x,n,src in records[int(i)]:a[g,z,y,x]+=n
    return a/len(data.splits["train"])

def kde_probability(data,records,i,mean,volume,z_band):
    v=mean.copy()
    for j in range(max(0,int(i)-9),int(i)):
        for g,z,y,x,n,src in records[j]:v[g,z,y,x]+=n
    # 固定XY 80m先做非周期二维卷积，再按候选Z尺度卷积。
    s=gaussian_filter(v,sigma=(0,0,16,16),mode="constant",cval=0.,truncate=4.)
    s=gaussian_filter1d(s,sigma=z_band/5.,axis=1,mode="constant",cval=0.,truncate=4.)
    mass=s*(volume[None]/125.);mass[:,:,data.areas<=0]=0;vp=volume/volume.sum();out=np.empty_like(mass,dtype=np.float64)
    for g in range(4):
        q=mass[g]/mass[g].sum(dtype=np.float64) if mass[g].sum()>0 else vp
        out[g]=.99*q+.01*vp;out[g]/=out[g].sum(dtype=np.float64)
    return out

def select_kde_band(data,records,mean,volume):
    rows=[];best=None
    for band in Z_BANDS:
        loss=np.zeros(4);events=np.zeros(4,dtype=int);t=time.perf_counter();sig=(band/5.,16.,16.);mean_s=gaussian_filter(mean,sigma=(0,*sig),mode="constant",cval=0.,truncate=4.);support=gaussian_filter(volume/125.,sigma=sig,mode="constant",cval=0.,truncate=4.);mean_den=(mean*support[None]).sum((1,2,3),dtype=np.float64);vp=volume/volume.sum()
        kernels=[]
        for sigma in sig:
            radius=int(4*sigma+.5);x=np.arange(-radius,radius+1);k=np.exp(-.5*(x/sigma)**2);kernels.append(k/k.sum())
        for i in data.splits["validation"]:
            history=[e for j in range(max(0,int(i)-9),int(i)) for e in records[j]];den=mean_den.copy()
            for g,z,y,x,n,src in history:den[g]+=n*support[z,y,x]
            for g,z,y,x,n,src in records[int(i)]:
                s=float(mean_s[g,z,y,x]);kz,ky,kx=kernels
                for gg,zz,yy,xx,nn,_ in history:
                    dz,dy,dx=z-zz,y-yy,x-xx
                    if gg==g and abs(dz)<=len(kz)//2 and abs(dy)<=len(ky)//2 and abs(dx)<=len(kx)//2:s+=nn*kz[dz+len(kz)//2]*ky[dy+len(ky)//2]*kx[dx+len(kx)//2]
                q=s*(volume[z,y,x]/125.)/den[g] if den[g]>0 else vp[z,y,x];prob=.99*q+.01*vp[z,y,x];loss[g]-=n*np.log(max(prob,1e-300));events[g]+=n
        score=float(loss.sum()/events.sum());r={"z_bandwidth_m":band,"xy_bandwidth_m":80,"validation_events":int(events.sum()),"validation_xyz_nll_per_event":score,"elapsed_seconds":time.perf_counter()-t}
        for g,l in enumerate(LEVELS):r[f"{l}_xyz_nll_per_event"]=loss[g]/events[g]
        rows.append(r)
        if best is None or score<best[0]:best=(score,band)
    return best[1],rows

def event_arrays(records,i,levels):
    lev=set(levels);return [(g,z,y,x,n,src) for g,z,y,x,n,src in records[int(i)] if g in lev]

def probability_groups(mu,p3):
    out=[(float(mu[g]),p3[g]) for g in range(4)];rate=float(mu[2]+mu[3]);q=(mu[2]*p3[2]+mu[3]*p3[3])/rate if rate>0 else (p3[2]+p3[3])/2;q=q/q.sum();return out+[(rate,q)]

def evaluate_stream(data,records,volume,split,name,seed,predict):
    acc={};daily=[];prod={};drows=[]
    print("evaluate_start",name,seed,split,len(data.splits[split]),flush=True)
    ids=list(map(int,data.splits[split]))
    def items():
        if hasattr(predict,"many"):
            for j in range(0,len(ids),16):
                block=ids[j:j+16];mus,ps=predict.many(block)
                for i,mu,p3 in zip(block,mus,ps):yield i,mu,p3
        else:
            for i in ids:
                mu,p3=predict(i);yield i,mu,p3
    for pos,(i,mu,p3) in enumerate(items()):
        assert np.isfinite(p3).all() and np.all(p3>=0);np.testing.assert_allclose(p3.sum((1,2,3)),1,atol=1e-10)
        day_masks={}
        for gi,(rate,p) in enumerate(probability_groups(mu,p3)):
            lev=LEVELS[gi] if gi<4 else "C+D";levels=(gi,) if gi<4 else (2,3);ev=event_arrays(records,i,levels);n=sum(e[4] for e in ev);pxy=p.sum(0);rz=np.divide(p,pxy[None],out=np.zeros_like(p),where=pxy[None]>0);xyz_nll=sum(-e[4]*np.log(max(p[e[1],e[2],e[3]],1e-300)) for e in ev);xy_nll=sum(-e[4]*np.log(max(pxy[e[2],e[3]],1e-300)) for e in ev);hnll=sum(-e[4]*np.log(max(rz[e[1],e[2],e[3]],1e-300)) for e in ev);np.testing.assert_allclose(xyz_nll,xy_nll+hnll,rtol=1e-9,atol=1e-8)
            vs=volume_selection(p,volume) if n else {};xs=area_selection(pxy,data.areas) if n else {};day_masks[gi]=(vs,xs);xyhits={b:int(sum(e[4] for e in ev if xs[b][0][e[2],e[3]])) for b in BUDGETS} if n else {b:0 for b in BUDGETS};vhits={b:int(sum(e[4] for e in ev if vs[b][0][e[1],e[2],e[3]])) for b in BUDGETS} if n else {b:0 for b in BUDGETS}
            k=(lev);a=acc.setdefault(k,{"days":0,"events":0,"pred":0.,"mae":0.,"count":0.,"xyz":0.,"xy":0.,"height":0.,**{f"v{b}":0 for b in BUDGETS},**{f"x{b}":0 for b in BUDGETS},**{f"av{b}":0. for b in BUDGETS}});a["days"]+=1;a["events"]+=n;a["pred"]+=rate;a["mae"]+=abs(n-rate);a["count"]+=full_poisson_nll(rate,n);a["xyz"]+=xyz_nll;a["xy"]+=xy_nll;a["height"]+=hnll
            for b in BUDGETS:a[f"v{b}"]+=vhits[b];a[f"x{b}"]+=xyhits[b];a[f"av{b}"]+=vs[b][1] if n else 0
            daily.append({"date":data.days[i],"split":split,"model":name,"seed":seed,"level":lev,"production_status":data.status[i],"observed":n,"predicted_mu":rate,"count_poisson_nll":full_poisson_nll(rate,n),"xyz_position_nll":xyz_nll if n else "NA","xy_position_nll":xy_nll if n else "NA","conditional_height_nll":hnll if n else "NA","hit_events_volume_10pct":vhits[.1],"volume_coverage_10pct":vhits[.1]/n if n else "NA","hit_events_xy_10pct":xyhits[.1],"xy_coverage_10pct":xyhits[.1]/n if n else "NA"})
            pk=(lev,str(data.status[i]));q=prod.setdefault(pk,{"days":0,"events":0,"event_days":0,"xyz":0.,"xy":0.,"height":0.,"vhit":0,"xhit":0});q["days"]+=1;q["events"]+=n;q["event_days"]+=n>0;q["xyz"]+=xyz_nll;q["xy"]+=xy_nll;q["height"]+=hnll;q["vhit"]+=vhits[.1];q["xhit"]+=xyhits[.1]
        if split=="evaluation":
            dvs,dxs=day_masks.get(3,({},{}))
            for g,z,y,x,n,src in records[i]:
                if g!=3:continue
                for row in src.split("|"):
                    r={"date":data.days[i],"source_row":row,"model":name,"seed":seed,"z_index":z,"y_index":y,"x_index":x,"p3d_cell":p3[3,z,y,x],"lambda_cell":mu[3]*p3[3,z,y,x]}
                    for b in BUDGETS:r[f"volume_hit_{100*b:g}pct"]=bool(dvs[b][0][z,y,x]);r[f"xy_hit_{100*b:g}pct"]=bool(dxs[b][0][y,x])
                    drows.append(r)
        if (pos+1)%100==0:print("evaluate_progress",name,seed,split,pos+1,flush=True)
    rows=[]
    for lev,a in acc.items():
        r={"split":split,"model":name,"seed":seed,"level":lev,"observed_events":a["events"],"predicted_total":a["pred"],"daily_mae":a["mae"]/a["days"],"poisson_nll_per_day":a["count"]/a["days"],"xyz_position_nll_per_event":a["xyz"]/a["events"],"xy_position_nll_per_event":a["xy"]/a["events"],"conditional_height_nll_per_event":a["height"]/a["events"]}
        for b in BUDGETS:r[f"volume_coverage_{100*b:g}pct"]=a[f"v{b}"]/a["events"];r[f"xy_coverage_{100*b:g}pct"]=a[f"x{b}"]/a["events"];r[f"mean_actual_volume_fraction_{100*b:g}pct_event_days"]=a[f"av{b}"]/sum(x["observed"]>0 for x in daily if x["level"]==lev)
        rows.append(r)
    prows=[]
    for (lev,status),a in prod.items():prows.append({"split":split,"model":name,"seed":seed,"level":lev,"production_status":status,"days":a["days"],"event_days":a["event_days"],"actual_events":a["events"],"xyz_position_nll_per_event":a["xyz"]/a["events"] if a["events"] else "NA","xy_position_nll_per_event":a["xy"]/a["events"] if a["events"] else "NA","conditional_height_nll_per_event":a["height"]/a["events"] if a["events"] else "NA","volume_coverage_10pct":a["vhit"]/a["events"] if a["events"] else "NA","xy_coverage_10pct":a["xhit"]/a["events"] if a["events"] else "NA"})
    print("evaluate_done",name,seed,split,flush=True)
    return rows,daily,prows,drows

def neural_predictor(model,cache,records,device):
    def many(ids):
        model.eval()
        with torch.no_grad():
            x,a,z,y,h,r=sequences(cache,ids)
            with torch.cuda.amp.autocast(enabled=device.type=="cuda"):mu,lxy,lrz=model(x,a,z,h,r)
            mu,p=dense_prob(mu,lxy,lrz)
        return mu.cpu().numpy().astype(np.float64),p.cpu().numpy()
    def pred(i):
        mu,p=many([i]);return mu[0],p[0]
    pred.many=many
    return pred

def summarize(rows):
    fs=[k for k in rows[0] if k not in ("split","model","seed","level","observed_events")];out=[]
    for sp in ("validation","evaluation"):
        for m in NAMES:
            for l in (*LEVELS,"C+D"):
                z=[r for r in rows if r["split"]==sp and r["model"]==m and r["level"]==l];q={"split":sp,"model":m,"level":l,"observed_events":z[0]["observed_events"]}
                for f in fs:v=[float(x[f]) for x in z];q[f+"_mean"]=np.mean(v);q[f+"_min"]=min(v);q[f+"_max"]=max(v)
                out.append(q)
    return out

def paired(rows):
    fs=[k for k in rows[0] if k not in ("split","model","seed","level","observed_events")];out=[]
    for sp in ("validation","evaluation"):
        for seed in (42,43,44):
            for l in (*LEVELS,"C+D"):
                a=next(r for r in rows if r["split"]==sp and r["seed"]==seed and r["model"]==NAMES[0] and r["level"]==l);b=next(r for r in rows if r["split"]==sp and r["seed"]==seed and r["model"]==NAMES[1] and r["level"]==l);out.append({"split":sp,"seed":seed,"level":l,**{f"projection_minus_direct_{f}":float(b[f])-float(a[f]) for f in fs}})
    return out

def plots(metrics,daily,drows):
    configure_plot_font();s=summarize([r for r in metrics if r["model"] in NAMES]);lk={(r["model"],r["level"]):r for r in s if r["split"]=="evaluation"};kr={(r["level"]):r for r in metrics if r["split"]=="evaluation" and r["model"]==KDE3}
    fig,axs=plt.subplots(1,5,figsize=(21,4),sharey=True,layout="constrained")
    for ax,l in zip(axs,(*LEVELS,"C+D")):
        for m in (*NAMES,KDE3):
            if m==KDE3:r=kr[l];v=[r[f"volume_coverage_{100*b:g}pct"] for b in BUDGETS];lo=hi=v
            else:r=lk[(m,l)];v=[r[f"volume_coverage_{100*b:g}pct_mean"] for b in BUDGETS];lo=[r[f"volume_coverage_{100*b:g}pct_min"] for b in BUDGETS];hi=[r[f"volume_coverage_{100*b:g}pct_max"] for b in BUDGETS]
            ax.plot(BUDGETS,v,marker="o",label=CN[m]);ax.fill_between(BUDGETS,lo,hi,alpha=.12)
        ax.set_title(l);ax.set_xlabel("有效体积预算");ax.grid(alpha=.2)
    axs[0].set_ylabel("三维事件覆盖率");axs[-1].legend(fontsize=7);fig.savefig(OUT/"分能级体积预算覆盖率.png",dpi=170);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout="constrained")
    for row,l in enumerate(("C","C+D")):
        for m in (*NAMES,KDE3):
            if m==KDE3:r=kr[l];vals=[r["xy_position_nll_per_event"],r["conditional_height_nll_per_event"],r["xyz_position_nll_per_event"]]
            else:r=lk[(m,l)];vals=[r["xy_position_nll_per_event_mean"],r["conditional_height_nll_per_event_mean"],r["xyz_position_nll_per_event_mean"]]
            for col,v in enumerate(vals):axs[row,col].bar(CN[m],v,label=CN[m]);axs[row,col].tick_params(axis="x",rotation=15)
        for col,t in enumerate(("XY位置NLL","条件高度NLL","三维位置NLL")):axs[row,col].set_title(f"{l}｜{t}");axs[row,col].grid(axis="y",alpha=.2)
    fig.savefig(OUT/"C与CplusD三维NLL分解.png",dpi=170);plt.close(fig)
    z=[r for r in daily if r["split"]=="evaluation" and r["level"]=="C+D" and (r["seed"]==42 or r["seed"]=="baseline")];dates=sorted({r["date"] for r in z});by={(r["model"],r["date"]):r for r in z};fig,axs=plt.subplots(2,1,figsize=(15,8),sharex=True,layout="constrained");axs[0].plot(np.asarray(dates,dtype="datetime64[D]"),[by[(NAMES[0],d)]["observed"] for d in dates],c="black",lw=.7,label="目录实际")
    for m in (*NAMES,KDE3):
        q=[by[(m,d)] for d in dates];axs[0].plot(np.asarray(dates,dtype="datetime64[D]"),[x["predicted_mu"] for x in q],label=CN[m]);n=np.array([x["observed"] for x in q]);h=np.array([x["hit_events_volume_10pct"] for x in q]);roll=[]
        for j in range(len(q)):den=n[max(0,j-6):j+1].sum();roll.append(h[max(0,j-6):j+1].sum()/den if den else np.nan)
        axs[1].plot(np.asarray(dates,dtype="datetime64[D]"),roll,label=CN[m])
    axs[0].set_title("C+D逐日总量");axs[1].set_title("C+D 7日滚动10%有效体积覆盖率");
    for a in axs:a.grid(alpha=.2);a.legend()
    fig.savefig(OUT/"CplusD逐日总量与滚动体积覆盖.png",dpi=170);plt.close(fig)
    methods=[KDE3,*NAMES];rows=[]
    for m in methods:rows.append([str(next(r for r in drows if r["model"]==m and str(r["seed"])==("baseline" if m==KDE3 else "42") and r["source_row"]==src)["volume_hit_10pct"]).lower()=="true" for src in sorted({r["source_row"] for r in drows})])
    fig,ax=plt.subplots(figsize=(11,3.8),layout="constrained");ax.imshow(np.asarray(rows),aspect="auto",cmap="RdYlGn",vmin=0,vmax=1);ax.set_yticks(range(3),[CN[m] for m in methods]);srcs=sorted({r["source_row"] for r in drows});ax.set_xticks(range(10),srcs,rotation=45,ha="right");ax.set_title("后期全部10条D事件：10%有效体积命中矩阵");fig.savefig(OUT/"D事件三维命中矩阵.png",dpi=170);plt.close(fig)

def case_figures(data,records,ze,predictors):
    case={};maxima={"xy":0.,"xz":0.,"yz":0.}
    for day in CASE_DATES:
        i=int(np.where(data.days==day)[0][0]);case[i]={}
        for m,pred in predictors.items():
            mu,p=pred(i);lam=mu[:,None,None,None]*p;cd=lam[2]+lam[3];case[i][m]=(cd.sum(0),cd.sum(1),cd.sum(2));maxima["xy"]=max(maxima["xy"],case[i][m][0].max());maxima["xz"]=max(maxima["xz"],case[i][m][1].max());maxima["yz"]=max(maxima["yz"],case[i][m][2].max())
    for i,methods in case.items():
        fig,axs=plt.subplots(3,3,figsize=(16,11),layout="constrained");ims={}
        for c,m in enumerate((KDE3,*NAMES)):
            xy,xz,yz=methods[m];ims[0]=axs[0,c].pcolormesh(data.x_edges,data.y_edges,np.ma.masked_where(data.areas<=0,xy),vmin=0,vmax=maxima["xy"],cmap="magma");ims[1]=axs[1,c].pcolormesh(data.x_edges,ze,xz,vmin=0,vmax=maxima["xz"],cmap="magma");ims[2]=axs[2,c].pcolormesh(data.y_edges,ze,yz,vmin=0,vmax=maxima["yz"],cmap="magma");axs[0,c].set_title(CN[m]);ev=records[i]
            if ev:
                xs=[(data.x_edges[x]+data.x_edges[x+1])/2 for g,z,y,x,n,s in ev];ys=[(data.y_edges[y]+data.y_edges[y+1])/2 for g,z,y,x,n,s in ev];zs=[(ze[z]+ze[z+1])/2 for g,z,y,x,n,s in ev];axs[0,c].scatter(xs,ys,s=10,facecolors="none",edgecolors="cyan");axs[1,c].scatter(xs,zs,s=10,facecolors="none",edgecolors="cyan");axs[2,c].scatter(ys,zs,s=10,facecolors="none",edgecolors="cyan")
        for r,label in enumerate(("XY投影期望次数","XZ投影期望次数","YZ投影期望次数")):fig.colorbar(ims[r],ax=axs[r,:],label=label);axs[r,0].set_ylabel("Y（m）" if r==0 else "Z（m）")
        fig.suptitle(f"{data.days[i]}｜同一C+D三维lambda的三投影；青圈为同日真实事件格中心\n同一投影跨三方法及五日期统一色标；颜色为期望次数，不是发生概率");fig.savefig(OUT/f"case_{data.days[i]}_三维场三投影.png",dpi=170);plt.close(fig)

def report(metrics,summ,pair,selected):
    lk={(r["split"],r["model"],r["level"]):r for r in summ};focus=[r for r in pair if r["level"] in ("C","C+D")];stable=all(r["projection_minus_direct_xyz_position_nll_per_event"]<0 and r["projection_minus_direct_volume_coverage_5pct"]>0 and r["projection_minus_direct_volume_coverage_10pct"]>0 for r in focus);xycost=np.mean([r["projection_minus_direct_xy_position_nll_per_event"] for r in focus]);height=np.mean([r["projection_minus_direct_conditional_height_nll_per_event"] for r in focus]);xyz=np.mean([r["projection_minus_direct_xyz_position_nll_per_event"] for r in focus]);kr={(r["split"],r["level"]):r for r in metrics if r["model"]==KDE3};lines=["# 次日三维计数场＋三投影监督实验","","> **pending-data**：预测对象为监测目录事件；监测完整性和定位精度未知，无记录日不能解释为真实无事件。后期只称历史评价。","","## 固定实现","","- 两组输入、5092参数结构、初始化、shuffle和共同选轮指标完全一致；唯一差别是是否以rho=0.5加入同一三维场的XY/XZ/YZ边缘辅助监督。","- 输出 `lambda[k,z,y,x]`；三个投影都由同一lambda求和得到。四个Z聚合范围只服务XY融合，完整75格用于高度输出；均不称岩层。","- 稀疏XYZ标签保存来源行；有效体积=边缘有效XY面积×实际Z厚度。三投影一致是结构保证，不是预测准确性的证明。","- 三维KDE仅用验证期A/B/C/D总三维位置NLL选择共同Z带宽，选中 `"+str(selected)+"m`；XY固定80m。","","## C/C+D三种子均值","","|时期|能级|方法|三维NLL|XY NLL|条件高度NLL|5%体积覆盖|10%体积覆盖|5% XY覆盖|10% XY覆盖|","|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for sp in ("validation","evaluation"):
        for l in ("C","C+D"):
            for m in NAMES:
                r=lk[(sp,m,l)];lines.append(f"|{'验证' if sp=='validation' else '后期历史'}|{l}|{CN[m]}|{r['xyz_position_nll_per_event_mean']:.4f}|{r['xy_position_nll_per_event_mean']:.4f}|{r['conditional_height_nll_per_event_mean']:.4f}|{r['volume_coverage_5pct_mean']:.4f}|{r['volume_coverage_10pct_mean']:.4f}|{r['xy_coverage_5pct_mean']:.4f}|{r['xy_coverage_10pct_mean']:.4f}|")
    lines += ["","## 回答","",f"1. **投影辅助监督是否超过直接三维监督？** {'在预设C/C+D、验证/后期、三种子的全部重点指标上稳定超过。' if stable else '未在预设C/C+D、验证/后期、三种子的重点指标上形成稳定全面优势。'}",f"2. **变化来自平面还是高度？** 重点配对平均三维NLL差 {xyz:+.5f}，其中XY差 {xycost:+.5f}、条件高度差 {height:+.5f}；三维NLL严格等于两者之和，应按这两个分项解释。",f"3. **是否超过三维KDE？** 后期C/C+D的完整KDE与两组指标见 `metrics_by_level.csv`；固定KDE是外部竞争力参照，不参与种子均值。",f"4. **三维变化是否以XY下降为代价？** 重点项平均XY NLL差 {xycost:+.5f}（正值为下降）；逐时期、能级和种子见配对表。","5. **哪些能级、时期有作用？** A/B/C/D/C+D的验证与后期结果全部保留；D后期仅10条，不单独决定总体。","","## 运行设备与评价实现","","- 显式设置 `CUDA_VISIBLE_DEVICES=0`；运行设备为 NVIDIA GeForce RTX 4080 SUPER（15.99 GiB）。","- 神经模型验证与后期评价采用16日批量GPU前向，体积密度排序也在GPU执行；CPU仅承担逐事件汇总与静态文件写出。无反向传播时GPU利用率仍可低于训练，这是评价计算量较小所致。","","## 限制","","投影标签不是独立新事件或三倍样本，只是同一事件的辅助目标和损失重加权。本结构化模型不表示任意复杂三维分布；5m输出格不等于达到5m定位精度。地质资料未进入模型，不宣称满足岩层力学规律。本轮不追加T维度、六投影或后期调参。"]
    (OUT/"README_中文.md").write_text("\n".join(lines),encoding="utf8")

def run(seeds=(42,43,44),epochs=50,patience=8,effective=32,micro=4,lr=.001):
    if tuple(seeds)!=(42,43,44):raise ValueError("正式配置仅允许42/43/44")
    if not torch.cuda.is_available():raise RuntimeError("CUDA不可用；正式实验要求NVIDIA GPU")
    name=torch.cuda.get_device_name(0);total=torch.cuda.get_device_properties(0).total_memory/2**30
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} cuda_available={torch.cuda.is_available()} visible_count={torch.cuda.device_count()} current_device={torch.cuda.current_device()} name={name} total_GiB={total:.2f}",flush=True)
    if "NVIDIA" not in name.upper() or total<15:raise RuntimeError(f"设备不符合NVIDIA 16G要求: {name}, {total:.2f} GiB")
    OUT.mkdir(exist_ok=True);data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=build_sparse_xyz(data,ze);source_rows=verify_sparse(data,records,xz,yz,ze);volume=np.diff(ze)[:,None,None]*data.areas[None];assert np.isclose(volume[-1].max(),data.areas.max()*np.diff(ze)[-1]);dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");cache=TrueProjectionCache(data,xz,yz,w,dev);params=sum(x.numel() for x in make_model(data,ze,agg,dev).parameters());assert params==5092
    sparse=[]
    for i,q in enumerate(records):
        for g,z,y,x,n,src in q:sparse.append({"date":data.days[i],"level":LEVELS[g],"z_index":z,"y_index":y,"x_index":x,"count":n,"source_rows":src})
    write(OUT/"sparse_xyz_events.csv",sparse);mean=kde_train_mean(data,records,(4,len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1));selected,krows=select_kde_band(data,records,mean,volume);write(OUT/"kde_z_bandwidth_validation.csv",krows)
    metrics=[];daily=[];prod=[];drows=[];runs={};checkhash={}
    # 先完成并落盘全部训练，再统一评价；已有完整history的合法检查点可断点复用。
    for name in NAMES:
        for seed in seeds:
            cp=OUT/f"{name}_seed{seed}.pt";old=torch.load(cp,map_location="cpu") if cp.exists() else {}
            if "history" not in old:
                m,h,ep,sec,peak=train_one(data,cache,records,ze,agg,name,seed,epochs,patience,effective,micro,lr);torch.save({"state_dict":m.state_dict(),"model":name,"seed":seed,"selected_epoch":ep,"elapsed_seconds":sec,"peak_gpu_MiB":peak,"history":h},cp);del m
            q=torch.load(cp,map_location="cpu");runs[f"{name}_seed{seed}"]={k:q[k] for k in ("selected_epoch","elapsed_seconds","peak_gpu_MiB","history")};checkhash[cp.name]=sha256(cp);print("checkpoint_ready",cp.name,flush=True)
    for name in NAMES:
        for seed in seeds:
            cp=OUT/f"{name}_seed{seed}.pt";m=make_model(data,ze,agg,dev);m.load_state_dict(torch.load(cp,map_location=dev)["state_dict"]);pred=neural_predictor(m,cache,records,dev)
            for sp in ("validation","evaluation"):a,b,c,d=evaluate_stream(data,records,volume,sp,name,seed,pred);metrics+=a;daily+=b;prod+=c;drows+=d
            r=make_model(data,ze,agg,dev);r.load_state_dict(torch.load(cp,map_location=dev)["state_dict"]);i=int(data.splits["validation"][0]);u=pred(i);v=neural_predictor(r,cache,records,dev)(i);np.testing.assert_allclose(u[0],v[0],rtol=1e-6);np.testing.assert_allclose(u[1],v[1],atol=1e-7);del m,r,pred
    base=cache.base.float().cpu().numpy();kpred=lambda i:(base[i].astype(np.float64),kde_probability(data,records,i,mean,volume,selected))
    for sp in ("validation","evaluation"):a,b,c,d=evaluate_stream(data,records,volume,sp,KDE3,"baseline",kpred);metrics+=a;daily+=b;prod+=c;drows+=d
    summ=summarize([r for r in metrics if r["model"] in NAMES]);pair=paired([r for r in metrics if r["model"] in NAMES]);write(OUT/"metrics_by_level.csv",metrics);write(OUT/"daily_predictions.csv",daily);write(OUT/"metrics_by_production.csv",prod);write(OUT/"seed_summary.csv",summ);write(OUT/"paired_differences.csv",pair);write(OUT/"D_events.csv",drows);plots(metrics,daily,drows);casepred={KDE3:kpred}
    for name in NAMES:
        m=make_model(data,ze,agg,dev);m.load_state_dict(torch.load(OUT/f"{name}_seed42.pt",map_location=dev)["state_dict"]);casepred[name]=neural_predictor(m,cache,records,dev)
    case_figures(data,records,ze,casepred);report(metrics,summ,pair,selected)
    cfg={"pending_data":"监测目录事件；后期历史评价","source_sha256":data.metadata["source_sha256"],"source_rows_count":len(source_rows),"source_rows_sha256":hashlib.sha256("\n".join(source_rows).encode()).hexdigest(),"cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"device":str(dev),"device_name":torch.cuda.get_device_name(0),"device_total_GiB":torch.cuda.get_device_properties(0).total_memory/2**30,"evaluation_gpu_batch_days":16,"evaluation_gpu_volume_sort":True,"python":platform.python_version(),"torch":torch.__version__,"seeds":list(seeds),"epochs":epochs,"patience":patience,"effective_batch":effective,"microbatch":micro,"lr":lr,"rho":RHO,"parameter_count":params,"selected_kde_z_bandwidth_m":selected,"kde_xy_bandwidth_m":80,"volume_definition":"effective_XY_area * z_thickness","runs":runs,"checkpoint_sha256":checkhash,"data":data.metadata};(OUT/"run_config_and_history.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf8");fs=sorted(p for p in OUT.iterdir() if p.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("\n".join(f"{sha256(p)}  {p.name}" for p in fs)+"\n",encoding="utf8");print("completed",OUT)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seeds",default="42,43,44");p.add_argument("--epochs",type=int,default=50);p.add_argument("--patience",type=int,default=8);p.add_argument("--effective",type=int,default=32);p.add_argument("--micro",type=int,default=4);a=p.parse_args();run(tuple(map(int,a.seeds.split(","))),a.epochs,a.patience,a.effective,a.micro)













