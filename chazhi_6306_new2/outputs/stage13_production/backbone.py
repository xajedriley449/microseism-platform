"""三个编码器共用3D时序模块、计数场解码器和投影损失。"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def seeded(seed,build):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);return build()

class SepConv(nn.Module):
    def __init__(self,ci,co):
        super().__init__();self.net=nn.Sequential(nn.Conv3d(ci,ci,3,padding=1,groups=ci),nn.Conv3d(ci,co,1))
    def forward(self,x):return self.net(x)

class ConvGRU(nn.Module):
    def __init__(self,h):
        super().__init__();self.gates=SepConv(2*h,2*h);self.candidate=SepConv(2*h,h)
    def forward(self,x,h):
        r,z=torch.sigmoid(self.gates(torch.cat([x,h],1))).chunk(2,1)
        n=torch.tanh(self.candidate(torch.cat([x,r*h],1)))
        return (1-z)*n+z*h

class EventSetEncoder(nn.Module):
    def __init__(self,h,shape):
        super().__init__();self.shape=tuple(shape);self.mlp=nn.Sequential(nn.Linear(11,2*h),nn.SiLU(),nn.Linear(2*h,h),nn.SiLU())
        self.mix=nn.Conv3d(h+1,h,1)
    def forward(self,tokens,index,mask):
        B,N,_=tokens.shape;V=math.prod(self.shape)
        features=self.mlp(tokens)*mask[...,None]
        pooled=features.new_zeros(B,V,features.shape[-1]);pooled.scatter_add_(1,index[...,None].expand_as(features),features)
        counts=features.new_zeros(B,V,1);counts.scatter_add_(1,index[...,None],mask[...,None].to(features.dtype))
        # log(N+1)保留数量，sum/sqrt(N)避免活跃日数值幅度爆炸；不截断事件。
        pooled=pooled/torch.sqrt(counts.clamp_min(1))
        field=torch.cat([pooled,torch.log1p(counts)],-1).transpose(1,2).reshape(B,-1,*self.shape)
        return self.mix(field)

class ForecastModel(nn.Module):
    def __init__(self,kind,shape,h,mean_counts,seed=42,auxiliary='none'):
        super().__init__()
        if kind not in ['A','B','C']:raise ValueError(kind)
        self.kind=kind;self.shape=tuple(shape);self.coarse=tuple((n+1)//2 for n in shape);self.h=h;self.auxiliary=auxiliary
        if kind in ['A','C']:
            self.grid_encoder=seeded(seed+11,lambda:nn.Sequential(nn.Conv3d(8,h,3,stride=2,padding=1),nn.SiLU(),SepConv(h,h)))
        if kind in ['B','C']:self.set_encoder=seeded(seed+23,lambda:EventSetEncoder(h,self.coarse))
        if kind=='C':
            self.fuse=nn.Conv3d(2*h,h,1,bias=False)
            with torch.no_grad():
                self.fuse.weight.zero_()
                for i in range(h):self.fuse.weight[i,i]=.5;self.fuse.weight[i,i+h]=.5
        self.common=seeded(seed+31,lambda:nn.Conv3d(6,h,1))
        self.temporal=seeded(seed+41,lambda:ConvGRU(h))
        self.refine=seeded(seed+51,lambda:nn.Sequential(SepConv(h,h),nn.SiLU()))
        self.spatial_head=seeded(seed+61,lambda:nn.Conv3d(h,4,1))
        self.rate_head=seeded(seed+71,lambda:nn.Sequential(nn.Linear(h+16,h),nn.SiLU(),nn.Linear(h,4)))
        if auxiliary in ['G','MG']:self.geo_encoder=seeded(seed+81,lambda:nn.Conv3d(8,h,1,bias=False))
        if auxiliary in ['M','MG']:self.mine_encoder=seeded(seed+91,lambda:nn.Conv3d(3,h,1,bias=False))
        z,y,x=torch.meshgrid(*[torch.linspace(-1,1,n) for n in self.coarse],indexing='ij')
        self.register_buffer('coordinates',torch.stack([x,y,z])[None])
        with torch.no_grad():
            self.spatial_head.weight.zero_();self.spatial_head.bias.zero_()
            self.rate_head[-1].weight.zero_()
            mu=torch.as_tensor(mean_counts,dtype=torch.float32).clamp_min(.01)
            self.rate_head[-1].bias.copy_(mu+torch.log(-torch.expm1(-mu)))
    def forward(self,b):
        B,T=b['grid'].shape[:2];state=b['grid'].new_zeros(B,self.h,*self.coarse)
        geo=None
        if self.auxiliary in ['G','MG']:geo=self.geo_encoder(F.adaptive_avg_pool3d(b['geology'],self.coarse))
        for t in range(T):
            if self.kind in ['A','C']:a=self.grid_encoder(b['grid'][:,t])
            if self.kind in ['B','C']:s=self.set_encoder(b['tokens'][:,t],b['event_index'][:,t],b['event_mask'][:,t])
            x=a if self.kind=='A' else s if self.kind=='B' else self.fuse(torch.cat([a,s],1))
            flags=b['flags'][:,t,:,None,None,None].expand(B,3,*self.coarse)
            x=x+self.common(torch.cat([self.coordinates.expand(B,-1,-1,-1,-1),flags],1))
            if geo is not None:x=x+geo
            if self.auxiliary in ['M','MG']:x=x+self.mine_encoder(F.adaptive_avg_pool3d(b['mining'][:,t],self.coarse))
            state=self.temporal(x,state)
        hidden=self.refine(state)
        logits=F.interpolate(self.spatial_head(hidden),size=self.shape,mode='trilinear',align_corners=False)
        rate=F.softplus(self.rate_head(torch.cat([hidden.mean((2,3,4)),b['global'][:,-1],b['global'].mean(1)],1)))+1e-6
        density=torch.softmax(logits.flatten(2),dim=-1).reshape_as(logits)
        return density*rate[:,:,None,None,None]

def projections(field):
    return {'XY':field.sum(2),'XZ':field.sum(3),'YZ':field.sum(4)}

def poisson_deviance_half(lam,y):
    return lam-y+torch.where(y>0,y*(torch.log(y.clamp_min(1e-12))-torch.log(lam.clamp_min(1e-12))),torch.zeros_like(y))

def forecast_loss(lam,y,mean_counts,cfg):
    mu=torch.as_tensor(mean_counts,device=lam.device,dtype=lam.dtype).clamp_min(.05)
    def normalized(a,b):
        V=math.prod(a.shape[2:]) if a.ndim>2 else 1
        dev=poisson_deviance_half(a,b).reshape(a.shape[0],4,-1).sum(-1)
        return (dev/(mu*(1+math.log(max(V,1))))).mean()
    loss=normalized(lam,y)
    p,q=projections(lam),projections(y)
    loss=loss+cfg['projection_loss_weight']*sum(normalized(p[k],q[k]) for k in p)/3
    return loss+cfg['day_loss_weight']*normalized(lam.sum((2,3,4)),y.sum((2,3,4)))
