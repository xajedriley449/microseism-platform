"""保持A的日编码器、ConvGRU、细化层和日总量头；直接解码二维图。"""
import itertools, math
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import ForecastModel, seeded
from .utils import VIEWS, AXES

class SixViewModel(ForecastModel):
    def __init__(self,shape,h,means,variant,seed=42,time_bins=4):
        super().__init__('A',shape,h,means,seed,auxiliary='none')
        if variant not in ('P3','P6','P6C'):raise ValueError(variant)
        self.variant=variant;self.time_bins=time_bins
        del self.spatial_head
        self.heads=nn.ModuleDict()
        for i,k in enumerate(VIEWS[:3] if variant=='P3' else VIEWS):
            self.heads[k]=seeded(seed+101+i,lambda k=k:nn.Conv2d(h,4,1) if k in VIEWS[:3] else nn.Conv1d(h,4*time_bins,1))
            # 与Stage08一样从空间均匀输出启动；共有头初始化严格相同。
            nn.init.zeros_(self.heads[k].weight);nn.init.zeros_(self.heads[k].bias)

    def encode(self,b,vectorized=True):
        B,D=b['grid'].shape[:2]
        if vectorized:
            encoded=self.grid_encoder(b['grid'].reshape(B*D,8,*self.shape)).reshape(B,D,self.h,*self.coarse)
            flags=b['flags'].reshape(B*D,3,1,1,1).expand(-1,-1,*self.coarse)
            common=self.common(torch.cat([self.coordinates.expand(B*D,-1,-1,-1,-1),flags],1)).reshape(B,D,self.h,*self.coarse)
        state=b['grid'].new_zeros(B,self.h,*self.coarse)
        for t in range(D):
            if vectorized:x=encoded[:,t]+common[:,t]
            else:
                flags=b['flags'][:,t,:,None,None,None].expand(B,3,*self.coarse)
                x=self.grid_encoder(b['grid'][:,t])+self.common(torch.cat([self.coordinates.expand(B,-1,-1,-1,-1),flags],1))
            state=self.temporal(x,state)
        return self.refine(state)

    def forward(self,b):
        hidden=self.encode(b)
        # 归一化、期望计数及损失保持float32，卷积可走AMP。
        r=self.rate_head(torch.cat([hidden.mean((2,3,4)),b['global'][:,-1],b['global'].mean(1)],1))
        mu=F.softplus(r.float())+1e-6
        Z,Y,X=self.shape;shapes={'XY':(Y,X),'XZ':(Z,X),'YZ':(Z,Y)}
        pools={'XY':hidden.mean(2),'XZ':hidden.mean(3),'YZ':hidden.mean(4)}
        if self.variant!='P3':
            pools.update(TX=hidden.mean((2,3)),TY=hidden.mean((2,4)),TZ=hidden.mean((3,4)))
        views={}
        for k,head in self.heads.items():
            a=head(pools[k]).float()
            if k in shapes:a=F.interpolate(a,size=shapes[k],mode='bilinear',align_corners=False)
            else:
                length={'TX':X,'TY':Y,'TZ':Z}[k]
                a=F.interpolate(a,size=length,mode='linear',align_corners=False).reshape(len(a),4,self.time_bins,length)
            q=torch.softmax(a.flatten(2),-1).reshape_as(a)
            views[k]=mu[:,:,None,None]*q
        return views,mu

def normalize(a):return a/a.sum(-1,keepdim=True).clamp_min(1e-30)

def fixed_time_views(views,prior):
    """P3空间边缘取两个视图的平均；P6反事实保留各TX自身空间边缘。"""
    out=dict(views)
    margins={'X':(views['XY'].sum(2)+views['XZ'].sum(2))/2,
             'Y':(views['XY'].sum(3)+views['YZ'].sum(2))/2,
             'Z':(views['XZ'].sum(3)+views['YZ'].sum(3))/2}
    for axis in 'XYZ':
        k='T'+axis
        spatial=views[k].sum(2) if k in views else margins[axis]
        out[k]=prior[None,:,:,None]*spatial[:,:,None,:]
    return out

def marginals(views):
    result={k:[] for k in 'TXYZ'}
    for view,a in views.items():
        q=a/a.sum((2,3),keepdim=True).clamp_min(1e-30)
        row,col=AXES[view];result[row].append(q.sum(3));result[col].append(q.sum(2))
    return result

def consistency_per_sample(views):
    terms=[]
    for arrays in marginals(views).values():
        for p,q in itertools.combinations(arrays,2):
            m=(p+q)/2
            js=.5*(p*(p.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())+
                   q*(q.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())).sum(-1)
            terms.append(js.mean(1))
    return torch.stack(terms).mean(0)

def poisson_half(a,y):
    a=a.float();y=y.float()
    return a-y+torch.where(y>0,y*(y.clamp_min(1e-30).log()-a.clamp_min(1e-30).log()),torch.zeros_like(y))

def loss_per_sample(views,mu,target,means,cfg,variant):
    scale=means.float().clamp_min(.05)[None]
    def term(k):
        a=views[k];n=math.prod(a.shape[2:])
        return (poisson_half(a,target[k]).sum((2,3))/(scale*(1+math.log(n)))).mean(1)
    total=sum(term(k) for k in VIEWS[:3])/3
    if variant!='P3':total=total+cfg['temporal_weight']*sum(term(k) for k in VIEWS[3:])/3
    count=target['XY'].sum((2,3))
    total=total+cfg['day_weight']*(poisson_half(mu,count)/scale).mean(1)
    if variant=='P6C':total=total+cfg['consistency_weight']*consistency_per_sample(views)
    return total

def high_score_per_sample(views,prior,target):
    # 六图复合泊松评分：不是四维联合分布NLL。P3也用相同六个目标。
    complete=fixed_time_views(views,prior) if 'TX' not in views else views
    return sum((complete[k][:,3]-target[k][:,3]*complete[k][:,3].clamp_min(1e-30).log()).sum((1,2)) for k in VIEWS)/6
