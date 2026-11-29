"""同一A/P6主干，共享次日/重建解码器；历史真值从不拼入预测评分。"""
import torch
from torch import nn
from torch.nn import functional as F
from .forecast import SixViewModel,loss_per_sample
from .backbone import seeded

def mask_inputs(b):
    """整日遮挡：所有事件派生输入一起隐藏；坐标仍为已知静态几何。"""
    m=b['hidden_day'].to(b['grid'].dtype)
    return {'grid':b['grid']*(1-m[:,:,None,None,None,None]),
      'global':b['global']*(1-m[:,:,None]),'flags':b['flags']*(1-m[:,:,None]),'hidden_day':m}

class HistoryModel(SixViewModel):
    def __init__(self,shape,h,means,variant,seed=42,time_bins=4):
        if variant not in ('R0_clean','R1_mask','R2_reconstruct'):raise ValueError(variant)
        super().__init__(shape,h,means,'P6',seed,time_bins)
        self.experiment_variant=variant
        self.mask_embedding=nn.Parameter(torch.zeros(h))
        self.reconstruction_query=seeded(seed+901,lambda:nn.Linear(7,h,bias=False))
        nn.init.zeros_(self.reconstruction_query.weight)

    def encode_history(self,b):
        B,D=b['grid'].shape[:2]
        encoded=self.grid_encoder(b['grid'].reshape(B*D,8,*self.shape)).reshape(B,D,self.h,*self.coarse)
        flags=b['flags'].reshape(B*D,3,1,1,1).expand(-1,-1,*self.coarse)
        common=self.common(torch.cat([self.coordinates.expand(B*D,-1,-1,-1,-1),flags],1)).reshape(B,D,self.h,*self.coarse)
        missing=b['hidden_day'][:,:,None,None,None,None]*self.mask_embedding[None,None,:,None,None,None]
        state=b['grid'].new_zeros(B,self.h,*self.coarse)
        for t in range(D):state=self.temporal(encoded[:,t]+common[:,t]+missing[:,t],state)
        return self.refine(state)

    def decode(self,hidden,b):
        r=self.rate_head(torch.cat([hidden.mean((2,3,4)),b['global'][:,-1],b['global'].mean(1)],1))
        mu=F.softplus(r.float())+1e-6
        Z,Y,X=self.shape;shapes={'XY':(Y,X),'XZ':(Z,X),'YZ':(Z,Y)}
        pools={'XY':hidden.mean(2),'XZ':hidden.mean(3),'YZ':hidden.mean(4),
          'TX':hidden.mean((2,3)),'TY':hidden.mean((2,4)),'TZ':hidden.mean((3,4))}
        result={}
        for k,head in self.heads.items():
            a=head(pools[k]).float()
            if k in shapes:a=F.interpolate(a,size=shapes[k],mode='bilinear',align_corners=False)
            else:
                length={'TX':X,'TY':Y,'TZ':Z}[k]
                a=F.interpolate(a,size=length,mode='linear',align_corners=False).reshape(len(a),4,self.time_bins,length)
            q=torch.softmax(a.flatten(2),-1).reshape_as(a);result[k]=mu[:,:,None,None]*q
        return result,mu

    def forward(self,b,mode='clean'):
        if mode=='clean':
            clean={**b,'hidden_day':torch.zeros_like(b['hidden_day'])}
            return self.decode(self.encode_history(clean),clean)
        if mode not in ('masked','reconstruction','both'):raise ValueError(mode)
        hidden_b=mask_inputs(b);hidden=self.encode_history(hidden_b)
        query=self.reconstruction_query(hidden_b['hidden_day'].to(hidden.dtype))[:,:,None,None,None]
        if mode=='masked':return self.decode(hidden,hidden_b)
        if mode=='reconstruction':return self.decode(hidden+query,hidden_b)
        return self.decode(hidden,hidden_b),self.decode(hidden+query,hidden_b)

def training_loss(model,b,y,means,cfg,autocast_context):
    with autocast_context():clean=model(b,'clean')
    base=loss_per_sample(*clean,y,means,cfg,'P6')
    zero=torch.zeros_like(base)
    if model.experiment_variant=='R0_clean':return base,torch.stack([base,zero,zero],1)
    with autocast_context():
        if model.experiment_variant=='R2_reconstruct':masked,reconstruction=model(b,'both')
        else:masked=model(b,'masked');reconstruction=None
    aug=loss_per_sample(*masked,y,means,cfg,'P6')
    w=cfg['masked_forecast_weight'];total=(1-w)*base+w*aug
    rec=zero
    if reconstruction is not None:
        rec_target={k:y['rec_'+k] for k in clean[0]}
        rec=loss_per_sample(*reconstruction,rec_target,means,cfg,'P6')*y['reconstruction_valid']
        total=total+cfg['reconstruction_weight']*rec
    return total,torch.stack([base,aug,rec],1)
