"""A fixed independent-six-head alternative to the existing common-field network."""
import copy
import math
import numpy as np
import torch
from torch import nn
from ._vendor.model import ProjectionNet, project_field
from ._vendor.data import VIEWS, require
from .common import seed_all, state_digest


class IndependentProjectionNet(nn.Module):
    """Same historical encoders/fusion; six positive projections without reconciliation.

    Axes: XY=(Y,X), XZ=(Z,X), YZ=(Z,Y), TX=(T,X), TY=(T,Y), TZ=(T,Z).
    Day derives from XY; the predeclared time output derives from TX. Neither
    adds an unsupervised independent head or an extra loss to the original objective.
    """
    def __init__(self, reference, mean_daily_count):
        super().__init__()
        self.encoders = copy.deepcopy(reference.encoders)
        self.fusion = copy.deepcopy(reference.fusion)
        self.z_bins, self.time_bins = reference.z_bins, reference.time_bins
        hidden = reference.encoders['xy'].hidden
        self.heads = nn.ModuleDict({
            'xy': nn.Conv2d(hidden, 1, 1),
            'xz': nn.Conv2d(3*hidden, 1, 1),
            'yz': nn.Conv2d(3*hidden, 1, 1),
            'tx': nn.Conv1d(2*hidden, self.time_bins, 1),
            'ty': nn.Conv1d(2*hidden, self.time_bins, 1),
            'tz': nn.Conv1d(3*hidden, self.time_bins, 1),
        })
        bias = math.log(math.expm1(max(float(mean_daily_count), 1e-6)))
        for head in self.heads.values():
            nn.init.normal_(head.weight, std=.01); nn.init.constant_(head.bias, bias)
        # Exactly the marginals of the original clipped-domain uniform volume prior.
        field = reference.volume_prior.detach().expand(1, self.time_bins, self.z_bins, -1, -1)
        for k, a in project_field(field).items():
            if k in VIEWS: self.register_buffer('prior_'+k, a)

    def forward(self, x):
        xy, xz, yz = [self.encoders[k](x[k]) for k in ('xy', 'xz', 'yz')]
        _, _, ny, nx = xy.shape
        fx = xz.mean(2).unsqueeze(2).expand(-1,-1,ny,-1)
        fy = yz.mean(2).unsqueeze(3).expand(-1,-1,-1,nx)
        common_z = torch.einsum('bczx,bczy->bcyx', xz, yz)/self.z_bins
        h = self.fusion(torch.cat([xy,fx,fy,common_z],1))
        hx, hy = h.mean(2), h.mean(3)
        zx, zy = xz.mean(3), yz.mean(3)
        features = dict(
            xy=h,
            xz=torch.cat([xz, hx.unsqueeze(2).expand(-1,-1,self.z_bins,-1),
                          zy.unsqueeze(3).expand(-1,-1,-1,nx)],1),
            yz=torch.cat([yz, hy.unsqueeze(2).expand(-1,-1,self.z_bins,-1),
                          zx.unsqueeze(3).expand(-1,-1,-1,ny)],1),
            tx=torch.cat([hx,xz.mean(2)],1),
            ty=torch.cat([hy,yz.mean(2)],1),
            tz=torch.cat([zx,zy,h.mean((2,3)).unsqueeze(2).expand(-1,-1,self.z_bins)],1))
        outputs = {}
        for k in VIEWS:
            logits = self.heads[k](features[k])
            if k in ('xy','xz','yz'): logits = logits[:,0]
            outputs[k] = nn.functional.softplus(logits)*getattr(self,'prior_'+k)
        outputs['day'] = outputs['xy'].sum((1,2))
        outputs['time'] = outputs['tx'].sum(2)
        return outputs


def build_pair(stage, stats, settings, seed):
    seed_all(seed, settings['threads'])
    common = ProjectionNet(stage['area'], stage['z_bins'], stage['bins'],
                           stats['mean_daily_count'], settings['hidden'])
    independent = IndependentProjectionNet(common, stats['mean_daily_count'])
    require(state_digest(common, True) == state_digest(independent, True), 'Shared initialization mismatch')
    return common, independent


def validate_predictions(pred, stage, ids, arm):
    np.testing.assert_array_equal(pred['ids'], ids)
    for k in (*VIEWS, 'day', 'time'):
        a = pred[k]
        shape = stage['labels'][k][ids].shape if k in VIEWS else (
            (len(ids),) if k == 'day' else (len(ids),stage['bins']))
        require(a.shape == shape and np.isfinite(a).all() and (a >= 0).all(), 'Invalid output: '+k)
        if k in VIEWS: require((a[:,~stage['masks'][k]] == 0).all(), 'Nonzero inactive rate: '+k)
    np.testing.assert_allclose(pred['xy'].sum((1,2)),pred['day'],rtol=5e-6,atol=1e-7)
    if arm == 'common':
        for k in VIEWS: np.testing.assert_allclose(pred[k].sum((1,2)),pred['day'],rtol=5e-6,atol=1e-7)
        for k in ('tx','ty','tz'): np.testing.assert_allclose(pred[k].sum(2),pred['time'],rtol=5e-6,atol=1e-7)
    else:
        require(arm == 'independent', 'Unknown arm')
        np.testing.assert_allclose(pred['tx'].sum(2),pred['time'],rtol=5e-6,atol=1e-7)
