"""One shared engineering branch, injected before either output structure."""
import copy
import numpy as np
import torch
from torch import nn
from ._legacy.models import build_pair as old_pair
from ._legacy._vendor.model import project_field
from ._legacy._vendor.data import VIEWS, require
from ._legacy.common import state_digest


class EngineeringEncoder(nn.Module):
    def __init__(self, hidden):
        super().__init__(); self.hidden=hidden
        self.gates=nn.Conv2d(7+hidden,4*hidden,3,padding=1)
        self.out=nn.Conv2d(hidden,hidden,1,bias=False)
        # The augmented and original models initially return identical predictions.
        nn.init.zeros_(self.out.weight)

    def forward(self,x):
        b,t,_,h,w=x.shape
        state=x.new_zeros((b,self.hidden,h,w));cell=torch.zeros_like(state)
        for j in range(t):
            i,f,o,g=self.gates(torch.cat([x[:,j],state],1)).chunk(4,1)
            cell=f.sigmoid()*cell+i.sigmoid()*g.tanh();state=o.sigmoid()*cell.tanh()
        available=(x[:,:,[2,3,6]].amax(dim=(1,2))>0).unsqueeze(1)
        return self.out(state)*available


class ConditionedNet(nn.Module):
    def __init__(self,base,condition,arm):
        super().__init__();self.base=base;self.engineering=condition;self.arm=arm

    def forward(self,x,return_field=False):
        m=self.base
        xy,xz,yz=[m.encoders[k](x[k]) for k in ('xy','xz','yz')]
        b,_,ny,nx=xy.shape
        fx=xz.mean(2).unsqueeze(2).expand(-1,-1,ny,-1)
        fy=yz.mean(2).unsqueeze(3).expand(-1,-1,-1,nx)
        zprod=torch.einsum('bczx,bczy->bcyx',xz,yz)/m.z_bins
        h=m.fusion(torch.cat([xy,fx,fy,zprod],1))+self.engineering(x['aux'])
        if self.arm=='common':
            logits=(m.xy_out(h).reshape(b,m.time_bins,m.z_bins,ny,nx)
                    +m.xz_out(xz).unsqueeze(3)+m.yz_out(yz).unsqueeze(4))/3
            field=nn.functional.softplus(logits+m.rate_bias)*m.volume_prior
            result=project_field(field)
            if return_field:result['field']=field
            return result
        require(not return_field,'Independent heads do not define a unique 4D field')
        hx,hy=h.mean(2),h.mean(3);zx,zy=xz.mean(3),yz.mean(3)
        features=dict(xy=h,
            xz=torch.cat([xz,hx.unsqueeze(2).expand(-1,-1,m.z_bins,-1),zy.unsqueeze(3).expand(-1,-1,-1,nx)],1),
            yz=torch.cat([yz,hy.unsqueeze(2).expand(-1,-1,m.z_bins,-1),zx.unsqueeze(3).expand(-1,-1,-1,ny)],1),
            tx=torch.cat([hx,xz.mean(2)],1),ty=torch.cat([hy,yz.mean(2)],1),
            tz=torch.cat([zx,zy,h.mean((2,3)).unsqueeze(2).expand(-1,-1,m.z_bins)],1))
        result={}
        for k in VIEWS:
            v=m.heads[k](features[k])
            if k in ('xy','xz','yz'):v=v[:,0]
            result[k]=nn.functional.softplus(v)*getattr(m,'prior_'+k)
        result['day']=result['xy'].sum((1,2));result['time']=result['tx'].sum(2)
        return result


def build_pair(stage,stats,settings,seed,mode='engineering'):
    pair=old_pair(stage,stats,settings,seed)
    if mode=='micro':return pair
    require(mode=='engineering','Unknown input mode')
    # Adding this branch neither changes old weights nor consumes the old initialization stream.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed)+10000)
        condition=EngineeringEncoder(settings['hidden'])
    a=ConditionedNet(pair[0],condition,'common')
    b=ConditionedNet(pair[1],copy.deepcopy(condition),'independent')
    require(state_digest(a.base,True)==state_digest(b.base,True),'Backbone initialization differs')
    require(state_digest(a.engineering)==state_digest(b.engineering),'Engineering initialization differs')
    return a,b
