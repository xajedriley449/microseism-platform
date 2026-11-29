"""Shared historical encoders, engineering branch, and one 4D field per energy band."""
import math
import torch
from torch import nn
from ._engineer.models import build_pair
from ._engineer._legacy._vendor.model import project_field, objective
from ._engineer._legacy.common import state_digest

BANDS = ('band1','band2','band3')
ARMS = ('high_only','multilevel')


class BandHead(nn.Module):
    def __init__(self, hidden, time_bins, z_bins, mean_count):
        super().__init__()
        self.time_bins=time_bins; self.z_bins=z_bins
        self.xy_out=nn.Conv2d(hidden,time_bins*z_bins,1)
        self.xz_out=nn.Conv2d(hidden,time_bins,1)
        self.yz_out=nn.Conv2d(hidden,time_bins,1)
        for layer in (self.xy_out,self.xz_out,self.yz_out):
            nn.init.normal_(layer.weight,std=.01);nn.init.zeros_(layer.bias)
        mean=max(float(mean_count),1e-6)
        self.rate_bias=nn.Parameter(torch.tensor(mean+math.log(-math.expm1(-mean)),dtype=torch.float32))


def decode(head,h,xz,yz,prior):
    b,_,ny,nx=h.shape
    logits=(head.xy_out(h).reshape(b,head.time_bins,head.z_bins,ny,nx)
            +head.xz_out(xz).unsqueeze(3)+head.yz_out(yz).unsqueeze(4))/3
    return nn.functional.softplus(logits+head.rate_bias)*prior


class Forecast(nn.Module):
    def __init__(self,core,arm,stats,seed,hidden):
        super().__init__();self.core=core;self.arm=arm
        if arm=='multilevel':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+20000)
                self.extra=nn.ModuleDict({b:BandHead(hidden,core.base.time_bins,core.base.z_bins,
                                        stats[b]['mean_daily_count']) for b in BANDS[:2]})

    def forward(self,x,return_field=False):
        if self.arm=='high_only': return {'band3':self.core(x,return_field=return_field)}
        m=self.core.base
        xy,xz,yz=[m.encoders[k](x[k]) for k in ('xy','xz','yz')]
        _,_,ny,nx=xy.shape
        fx=xz.mean(2).unsqueeze(2).expand(-1,-1,ny,-1)
        fy=yz.mean(2).unsqueeze(3).expand(-1,-1,-1,nx)
        zprod=torch.einsum('bczx,bczy->bcyx',xz,yz)/m.z_bins
        h=m.fusion(torch.cat([xy,fx,fy,zprod],1))+self.core.engineering(x['aux'])
        result={}
        for b in BANDS:
            head=m if b=='band3' else self.extra[b]
            field=decode(head,h,xz,yz,m.volume_prior)
            result[b]=project_field(field)
            if return_field:result[b]['field']=field
        return result


def build(stage,stats,settings,seed,arm):
    if arm not in ARMS: raise ValueError('Unknown arm')
    pair=build_pair(stage,stats['band3'],settings,seed,mode='engineering')
    core=pair[0];del pair
    return Forecast(core,arm,stats,seed,settings['hidden'])


def initialization(model):
    return dict(shared_and_high_initial_sha256=state_digest(model.core),
                parameters=sum(p.numel() for p in model.parameters()),
                shared_and_high_parameters=sum(p.numel() for p in model.core.parameters()))


def loss_function(outputs,targets,masks,stats,weights):
    losses=[];parts={}
    for band in outputs:
        loss,detail=objective(outputs[band],targets[band],masks,stats[band],*weights)
        losses.append(loss)
        parts[band+'_objective']=loss
        for k in ('primary','spatial','temporal'):parts[band+'_'+k]=detail[k]
    return torch.stack(losses).mean(),parts
