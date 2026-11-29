"""One nonnegative future count field; all probability scores share its Poisson model."""
import math
import numpy as np
import torch
from torch import nn
from .data import VIEWS, require


class HistoryEncoder(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(3+hidden, 4*hidden, 3, padding=1)

    def forward(self, x):
        b, t, _, h, w = x.shape
        state = x.new_zeros((b,self.hidden,h,w)); cell = torch.zeros_like(state)
        for j in range(t):
            i,f,o,g = self.gates(torch.cat([x[:,j],state],1)).chunk(4,1)
            cell = f.sigmoid()*cell + i.sigmoid()*g.tanh()
            state = o.sigmoid()*cell.tanh()
        return state


def project_field(rate):
    """rate axes: B,T,Z,Y,X; outputs axes match hard target labels."""
    return dict(xy=rate.sum((1,2)), xz=rate.sum((1,3)), yz=rate.sum((1,4)),
                tx=rate.sum((2,3)), ty=rate.sum((2,4)), tz=rate.sum((3,4)),
                day=rate.sum((1,2,3,4)), time=rate.sum((2,3,4)))


class ProjectionNet(nn.Module):
    def __init__(self, area, z_bins, time_bins, mean_daily_count, hidden=16):
        super().__init__()
        self.z_bins, self.time_bins = int(z_bins), int(time_bins)
        self.encoders = nn.ModuleDict({k:HistoryEncoder(hidden) for k in ('xy','xz','yz')})
        self.fusion = nn.Sequential(nn.Conv2d(4*hidden,hidden,1),nn.Tanh())
        self.xy_out = nn.Conv2d(hidden, time_bins*z_bins, 1)
        self.xz_out = nn.Conv2d(hidden, time_bins, 1)
        self.yz_out = nn.Conv2d(hidden, time_bins, 1)
        for layer in (self.xy_out,self.xz_out,self.yz_out):
            nn.init.normal_(layer.weight,std=.01); nn.init.zeros_(layer.bias)
        mean_daily_count = max(float(mean_daily_count), 1e-6)
        self.rate_bias = nn.Parameter(torch.tensor(math.log(math.expm1(mean_daily_count)),dtype=torch.float32))
        a = torch.as_tensor(area,dtype=torch.float32)
        self.register_buffer('volume_prior', (a/a.sum())[None,None,None]/(time_bins*z_bins))

    def forward(self, x, return_field=False):
        # Deliberately no TX/TY/TZ input keys or encoders in any experiment arm.
        xy,xz,yz = [self.encoders[k](x[k]) for k in ('xy','xz','yz')]
        b,_,ny,nx = xy.shape
        fx = xz.mean(2).unsqueeze(2).expand(-1,-1,ny,-1)
        fy = yz.mean(2).unsqueeze(3).expand(-1,-1,-1,nx)
        common_z = torch.einsum('bczx,bczy->bcyx',xz,yz)/self.z_bins
        h = self.fusion(torch.cat([xy,fx,fy,common_z],1))
        logits = (self.xy_out(h).reshape(b,self.time_bins,self.z_bins,ny,nx)
                  + self.xz_out(xz).unsqueeze(3) + self.yz_out(yz).unsqueeze(4))/3
        rate = nn.functional.softplus(logits+self.rate_bias)*self.volume_prior
        outputs = project_field(rate)
        if return_field:
            outputs['field'] = rate
        return outputs


def occupancy_probability(rate):
    return -torch.expm1(-rate)


def occupancy_bce(rate, target):
    # Stable Bernoulli NLL under Poisson occupancy p=1-exp(-lambda).
    return (1-target)*rate - target*torch.log((-torch.expm1(-rate)).clamp_min(1e-12))


def poisson_deviance(rate, count):
    # Half deviance, with a continuous definition at count=0; no factorial constants.
    return rate-count+count*(torch.log(count.clamp_min(1))-torch.log(rate.clamp_min(1e-12)))


def entropy(p):
    p = min(max(float(p),1e-7),1-1e-7)
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def fit_loss_stats(stage, train):
    y = stage['labels']['xy'][train][:,stage['masks']['xy']] > 0
    require(0 < y.mean() < 1 and 0 < y.any(1).mean() < 1, 'Training needs positive and negative days')
    stats = dict(cell_entropy=entropy(y.mean()), day_entropy=entropy(y.any(1).mean()),
                 mean_daily_count=float(stage['labels']['xy'][train].sum((1,2)).mean()), normalizers={})
    for k in VIEWS:
        counts = stage['labels'][k][train][:,stage['masks'][k]].astype(np.float64)
        mean = max(float(counts.mean()), 1e-12)
        dev = mean-counts + counts*(np.log(np.maximum(counts,1))-np.log(mean))
        stats['normalizers'][k] = max(float(dev.mean()), 1e-7)
    return stats


def objective(outputs, targets, masks, stats, spatial_weight, temporal_weight):
    """All arms use identical main loss; SIX adds temporal to the same spatial weight."""
    xy = targets['xy']; day_target = (xy.flatten(1).sum(1)>0).float()
    cell = occupancy_bce(outputs['xy'][:,masks['xy']], (xy[:,masks['xy']]>0).float()).mean()
    day = occupancy_bce(outputs['day'],day_target).mean()
    primary = .5*(cell/stats['cell_entropy']+day/stats['day_entropy'])
    components = {}
    for k in ('xz','yz','tx','ty','tz'):
        components[k] = poisson_deviance(outputs[k][:,masks[k]],targets[k][:,masks[k]]).mean()/stats['normalizers'][k]
    spatial = .5*(components['xz']+components['yz'])
    temporal = (components['tx']+components['ty']+components['tz'])/3
    loss = primary + spatial_weight*spatial + temporal_weight*temporal
    return loss, dict(primary=primary, cell_bce=cell, day_bce=day, spatial=spatial, temporal=temporal, **components)
