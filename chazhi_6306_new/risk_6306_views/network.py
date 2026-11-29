"""Axis-aware fusion and separate next-day event-occurrence head, same model in all arms."""
import math
import torch
from torch import nn


class HistoryEncoder(nn.Module):
    def __init__(self,hidden=16):
        super().__init__(); self.hidden=hidden
        self.gates=nn.Conv2d(3+hidden,4*hidden,3,padding=1)

    def forward(self,x):
        b,t,_,h,w=x.shape
        state=x.new_zeros((b,self.hidden,h,w)); cell=torch.zeros_like(state)
        for j in range(t):
            i,f,o,g=self.gates(torch.cat([x[:,j],state],1)).chunk(4,1)
            cell=f.sigmoid()*cell+i.sigmoid()*g.tanh()
            state=o.sigmoid()*cell.tanh()
        return state


class TimeEncoder(nn.Module):
    def __init__(self,hidden=16):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(3,hidden,3,padding=1),nn.Tanh(),
                                  nn.Conv2d(hidden,hidden,(10,1)),nn.Tanh())

    def forward(self,x):
        return self.layers(x).squeeze(2)


class SixViewNet(nn.Module):
    def __init__(self,cell_prevalence,day_prevalence,hidden=16):
        super().__init__()
        self.spatial=nn.ModuleDict({k:HistoryEncoder(hidden) for k in ['xy','xz','yz']})
        self.temporal=nn.ModuleDict({k:TimeEncoder(hidden) for k in ['tx','ty','tz']})
        # 7 aligned XY feature maps: XY, XZ, YZ, common-Z interaction, TX, TY, TZ context.
        self.fusion=nn.Sequential(nn.Conv2d(7*hidden,hidden,1),nn.Tanh())
        self.cell_head=nn.Conv2d(hidden,1,1)
        self.day_head=nn.Linear(hidden,1)
        for head,p in [(self.cell_head,cell_prevalence),(self.day_head,day_prevalence)]:
            nn.init.normal_(head.weight,std=.01)
            p=min(max(float(p),1e-7),1-1e-7)
            nn.init.constant_(head.bias,math.log(p/(1-p)))

    def forward(self,x):
        xy=self.spatial['xy'](x['xy']); xz=self.spatial['xz'](x['xz']); yz=self.spatial['yz'](x['yz'])
        _,_,ny,nx=xy.shape
        fx=xz.mean(2).unsqueeze(2).expand(-1,-1,ny,-1)
        fy=yz.mean(2).unsqueeze(3).expand(-1,-1,-1,nx)
        common_z=torch.einsum('bczx,bczy->bcyx',xz,yz)/xz.shape[2]
        tx=self.temporal['tx'](x['tx']).unsqueeze(2).expand(-1,-1,ny,-1)
        ty=self.temporal['ty'](x['ty']).unsqueeze(3).expand(-1,-1,-1,nx)
        tz=self.temporal['tz'](x['tz']).mean(2)[:,:,None,None].expand(-1,-1,ny,nx)
        features=self.fusion(torch.cat([xy,fx,fy,common_z,tx,ty,tz],1))
        return self.cell_head(features),self.day_head(features.mean((2,3))).squeeze(1)


def binary_entropy(p):
    p=min(max(float(p),1e-7),1-1e-7)
    return -p*math.log(p)-(1-p)*math.log(1-p)


def multitask_loss(cell_logits,day_logits,target,entropies):
    # Equal contribution relative to each task's train-only constant-prevalence loss.
    day_target=target.flatten(1).any(1).float()
    cell=nn.functional.binary_cross_entropy_with_logits(cell_logits,target)
    day=nn.functional.binary_cross_entropy_with_logits(day_logits,day_target)
    return .5*(cell/entropies[0]+day/entropies[1]),cell,day
