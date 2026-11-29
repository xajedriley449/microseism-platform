"""共享因果时间卷积；先验残差只改变T分配，不改变P6空间边缘。"""
import torch
from torch import nn
from torch.nn import functional as F

class TimeHead(nn.Module):
    def __init__(self,stats,cfg,lengths,seed):
        super().__init__();torch.manual_seed(seed)
        h=cfg['hidden_channels'];self.bound=cfg['residual_bound'];self.floor=cfg['prior_floor']
        self.input=nn.Conv2d(26,h,(1,3),padding=(0,1))
        self.blocks=nn.ModuleList([nn.Conv2d(h,h,(3,1),dilation=(d,1)) for d in (1,2,4,8)])
        self.output=nn.Conv1d(h,16,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.register_buffer('prior',torch.tensor(stats['prior'],dtype=torch.float32)[None,None,:,:,None])
        self.register_buffer('rates',torch.tensor(stats['rate'],dtype=torch.float32).clamp_min(cfg['minimum_class_rate']))
        mask=torch.zeros(3,max(lengths))
        for a,n in enumerate(lengths):mask[a,:n]=1
        self.register_buffer('position_mask',mask)
        self.kl_weight=cfg['prior_kl_weight']
    def forward(self,x):
        b,a,c,t,l=x.shape
        z=F.silu(self.input(x.reshape(b*a,c,t,l)))
        for conv,d in zip(self.blocks,(1,2,4,8)):
            z=F.silu(z+conv(F.pad(z,(0,0,2*d,0))))
        r=self.output(z[:,:,-1,:]).float().reshape(b,a,4,4,l)
        r=self.bound*torch.tanh(r/self.bound)
        p=torch.softmax(self.prior.log()+r,dim=3)
        return self.floor*self.prior+(1-self.floor)*p

def loss_per_sample(model,p,y):
    # 条件时间交叉熵；每日各能级按拟合段平均事件率缩放，三个轴不视为独立事件。
    ce=-(y*p.clamp_min(1e-12).log()).sum((3,4)).mean(1)
    ce=(ce/model.rates[None]).mean(1)
    kl=(model.prior*(model.prior.log()-p.clamp_min(1e-12).log())).sum(3)
    mask=model.position_mask[None,:,None,:]
    kl=(kl*mask).sum((1,2,3))/(mask.sum()*4)
    return ce+model.kl_weight*kl
