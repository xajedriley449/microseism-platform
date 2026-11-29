"""普通等宽高度与170孔层序的16通道公平表示及扩展模型。"""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from vertical_projection_baseline import History,VerticalProjectionModel,state_sha256
from vertical_mining_ablation import load_borehole170_layers

def equal_intervals(z_min=-659.61,z_max=-288.68,n=15):
    e=np.linspace(z_max,z_min,n+1)
    return [{'layer':f'A{i+1:02d}','top_z_m':float(e[i]),'bottom_z_m':float(e[i+1])} for i in range(n)]

def geology_intervals():
    return [{k:x[k] for k in ('layer','top_z_m','bottom_z_m')} for x in load_borehole170_layers()]

def encode_height(z_edges,intervals):
    """15个真实厚度交叠占比 + 交叠加权的层内坐标2u-1。"""
    ze=np.asarray(z_edges,float);f=np.zeros((15,len(ze)-1),np.float32);r=np.zeros(len(ze)-1,np.float32)
    if len(intervals)!=15:raise AssertionError('interval count')
    for k,(a,b) in enumerate(zip(ze[:-1],ze[1:])):
        for j,L in enumerate(intervals):
            bottom,top=L['bottom_z_m'],L['top_z_m'];lo=max(a,bottom);hi=min(b,top)
            if hi>lo:
                w=(hi-lo)/(b-a);f[j,k]=w;r[k]+=w*(2*((lo+hi)/2-bottom)/(top-bottom)-1)
    out=np.r_[f,r[None]]
    if not np.allclose(f.sum(0),1,atol=2e-6) or np.max(abs(r))>1+2e-6:raise AssertionError('height encoding conservation')
    return out

class LazyConditions:
    """仅在batch索引时广播16通道，避免复制全年静态特征。"""
    def __init__(self,mining,height,horizontal):self.mining=mining;self.height=np.asarray(height,np.float16);self.horizontal=horizontal
    def __getitem__(self,idx):
        m=np.asarray(self.mining[idx]);h=np.broadcast_to(self.height[None,:,:,None],(len(m),16,self.height.shape[1],self.horizontal))
        return np.concatenate([m,h],axis=1)

class HeightProjectionModel(nn.Module):
    def __init__(self):
        super().__init__();self.history=History();self.fusion=nn.Conv2d(44,16,3,padding=1);self.head=nn.Conv2d(16,1,1)
    def forward(self,sequence,conditions,log_cell_area):
        hidden=self.history(sequence);logits=self.head(F.silu(self.fusion(torch.cat([hidden,conditions],1)))).squeeze(1).float()
        return F.log_softmax((logits+log_cell_area).flatten(1),dim=1).reshape_as(logits)

def expanded_initial(seed):
    """按真实基线调用顺序重建7697初态，复制前28通道并零扩展16通道。"""
    torch.manual_seed(seed);base=VerticalProjectionModel();model=HeightProjectionModel()
    model.history.load_state_dict(copy.deepcopy(base.history.state_dict()));model.head.load_state_dict(copy.deepcopy(base.head.state_dict()))
    with torch.no_grad():model.fusion.weight.zero_();model.fusion.weight[:,:28].copy_(base.fusion.weight);model.fusion.bias.copy_(base.fusion.bias)
    assert sum(p.numel() for p in model.parameters())==10001 and not torch.count_nonzero(model.fusion.weight[:,28:])
    return model,base,state_sha256(base.state_dict())
