"""冻结总量与XY概率的条件高度修正纯函数。"""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LEVELS=("A","B","C","D")

def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def interval_fractions(z_edges, intervals):
    """返回[类别,Z]真实相交厚度/格厚；区间为(top,bottom)，可升降序。"""
    ze=np.asarray(z_edges,float); out=np.zeros((len(intervals),len(ze)-1),np.float32)
    for j,(u,v) in enumerate(intervals):
        lo,hi=sorted((float(u),float(v)))
        for z,(a,b) in enumerate(zip(ze[:-1],ze[1:])):
            out[j,z]=max(0.,min(b,hi)-max(a,lo))/(b-a)
    if not np.allclose(out.sum(0),1,atol=1e-6): raise ValueError("高度分区未覆盖完整Z域")
    return out

def regular_static(z_edges):
    lo,hi=float(z_edges[0]),float(z_edges[-1])
    def parts(n):
        e=np.linspace(lo,hi,n+1); return interval_fractions(z_edges,list(zip(e[1:],e[:-1])))
    return np.concatenate((parts(15),parts(8)),axis=0)

def geology_static(z_edges,layers):
    try:from .kde_borehole170 import layer_fractions
    except ImportError:from kde_borehole170 import layer_fractions
    lf=layer_fractions(z_edges,layers).astype(np.float32)
    names=[]
    for x in layers:
        if x["lithology"] not in names:names.append(x["lithology"])
    lith=np.stack([lf[[i for i,x in enumerate(layers) if x["lithology"]==n]].sum(0) for n in names])
    if len(names)!=8 or not np.allclose(lf.sum(0),1,atol=1e-6) or not np.allclose(lith.sum(0),1,atol=1e-6):raise ValueError("170孔层段/岩性比例不守恒")
    return np.concatenate((lf,lith),axis=0).astype(np.float32),names

def history_features(records,z_edges):
    """目标日前1/3/9日累计特征；records逐日(g,z,y,x,n,...)。"""
    n=len(records);Z=len(z_edges)-1; out=np.zeros((n,26,Z),np.float32)
    daily=np.zeros((n,4,Z),np.float32)
    for i,q in enumerate(records):
        for g,z,y,x,c,*_ in q:daily[i,g,z]+=c
    cs=np.concatenate((np.zeros((1,4,Z)),np.cumsum(daily,axis=0)),axis=0)
    for i in range(n):
        ch=[]
        for w in (1,3,9):ch.extend(np.log1p(cs[i]-cs[max(0,i-w)]))
        out[i,:12]=np.asarray(ch)
        for j,w in enumerate((1,3,9)):
            q=np.log1p((cs[i]-cs[max(0,i-w)]).sum(1));out[i,12+4*j:16+4*j]=q[:,None]
    centers=(np.asarray(z_edges[:-1])+np.asarray(z_edges[1:]))/2
    out[:,24]=(2*(centers-z_edges[0])/(z_edges[-1]-z_edges[0])-1)[None]
    out[:,25]=(np.diff(z_edges)/5.)[None]
    return out

def build_inputs(history,static):
    if history.shape[1]!=26 or static.shape[0]!=23:raise ValueError("固定输入必须为26+23通道")
    return np.concatenate((history,np.broadcast_to(static[None],(len(history),*static.shape))),axis=1).astype(np.float32)

class HeightCorrector(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Conv1d(49,16,3,padding=1),nn.SiLU(),nn.Conv1d(16,16,3,padding=1),nn.SiLU(),nn.Conv1d(16,4,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return 2*torch.tanh(self.net(x)/2)

def corrected_log_r(lrz,delta):
    """lrz[B,4,Z,Y,X]；delta[B,4,Z]，逐XY列沿Z归一。"""
    return F.log_softmax(lrz.float()+delta.float()[...,None,None],dim=2)

def event_height_loss(logr,events):
    """固定全训练期N_g加权的批量分子；events列[b,g,z,y,x,n]。"""
    out=torch.zeros(4,device=logr.device)
    if len(events):
        b,g,z,y,x,n=events.T;out.scatter_add_(0,g,-n.float()*logr[b,g,z,y,x])
    return out

def cd_conditional_nll(lxy,logr,mu,events):
    """C+D先合并lambda后计算条件高度NLL；events仅C/D。"""
    if not len(events):return logr.new_tensor(0.)
    b,g,z,y,x,n=events.T; keep=(g>=2);b,g,z,y,x,n=[q[keep] for q in (b,g,z,y,x,n)]
    terms=torch.stack([mu[b,k].log()+lxy[b,k,y,x] for k in (2,3)],1)
    num=torch.logsumexp(terms+torch.stack([logr[b,k,z,y,x] for k in (2,3)],1),1)
    den=torch.logsumexp(terms,1)
    return (n.float()*(den-num)).sum()/n.sum().clamp_min(1)

def gpu_volume_selections(p,volume,budgets=(.01,.025,.05,.1,.2)):
    """在GPU按p/体积稳定降序一次，派生全部体积预算掩膜。"""
    q=p.reshape(-1);v=volume.reshape(-1).to(device=p.device,dtype=p.dtype)
    order=torch.argsort(q/v,descending=True,stable=True);cum=torch.cumsum(v[order],0);total=v.sum();out={}
    for budget in budgets:
        n=int(torch.searchsorted(cum,total*budget,right=False).item())+1
        mask=torch.zeros(q.numel(),dtype=torch.bool,device=p.device);mask[order[:n]]=True
        out[budget]=(mask.reshape(p.shape),float((cum[n-1]/total).item()))
    return out

def compact_case_projections(p):
    """案例缓存只保存绘图需要的XZ/YZ投影，不保存完整XYZ场。"""
    return {'xz':p.sum(dim=1).detach().cpu().numpy(),'yz':p.sum(dim=2).detach().cpu().numpy()}

def protocol_hash(payload):return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()