"""A 主干 + 生产活动调制与日总量有界修正；四组使用同一监督。"""
import itertools
import math
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import ForecastModel, seeded
from .utils import VIEWS, AXES
from .production import FEATURES


class FusionModel(ForecastModel):
    def __init__(self, shape, h, means, variant, seed, prior, cfg):
        super().__init__('A', shape, h, means, seed, auxiliary='none')
        self.variant = variant
        self.projection, self.aux = variant.split('_')
        if self.projection not in ('P3', 'P6') or self.aux not in ('N', 'ACT'):
            raise ValueError(variant)
        del self.spatial_head
        self.register_buffer('time_prior', torch.as_tensor(prior, dtype=torch.float32))
        self.time_residual_bound = cfg['time_residual_bound']
        self.activity_rate_bound=cfg['activity_rate_bound']
        self.activity_modulation_bound=cfg['activity_modulation_bound']
        # N分支不执行；分配参数数相同不代表有效容量完全相同。
        self.condition=seeded(seed+81,lambda:nn.Sequential(
            nn.Linear(len(FEATURES),h),nn.SiLU(),nn.Linear(h,2*h)))
        self.activity_rate=seeded(seed+91,lambda:nn.Sequential(
            nn.Linear(2*len(FEATURES),h),nn.SiLU(),nn.Linear(h,4)))
        for module in (self.condition,self.activity_rate):
            nn.init.zeros_(module[-1].weight);nn.init.zeros_(module[-1].bias)
        self.heads = nn.ModuleDict()
        for i, k in enumerate(VIEWS[:3] if self.projection == 'P3' else VIEWS):
            self.heads[k] = seeded(seed+101+i, lambda k=k:
                nn.Conv2d(h, 4, 1) if k in VIEWS[:3] else nn.Conv1d(h, 16, 1))
            nn.init.zeros_(self.heads[k].weight)
            nn.init.zeros_(self.heads[k].bias)

    def encode(self, b):
        B, D = b['grid'].shape[:2]
        encoded = self.grid_encoder(b['grid'].reshape(B*D, 8, *self.shape)).reshape(B, D, self.h, *self.coarse)
        flags = b['flags'].reshape(B*D, 3, 1, 1, 1).expand(-1, -1, *self.coarse)
        common = self.common(torch.cat([self.coordinates.expand(B*D, -1, -1, -1, -1), flags], 1)).reshape(B, D, self.h, *self.coarse)
        state = b['grid'].new_zeros(B, self.h, *self.coarse)
        for d in range(D):
            x = encoded[:, d] + common[:, d]
            if self.aux == 'ACT':
                activity=b['activity'][:,d]
                gate=activity[:,5:6,None,None,None]
                scale,shift=self.condition(activity).chunk(2,1)
                scale=scale[:,:,None,None,None];shift=shift[:,:,None,None,None]
                x=x+gate*self.activity_modulation_bound*(torch.tanh(scale)*x+torch.tanh(shift))
            state = self.temporal(x, state)
        return self.refine(state)

    def forward(self, b):
        hidden = self.encode(b)
        # 必须关闭 autocast 包住整个日总量 MLP，仅在输出处 .float() 无法消除 BF16 量化。
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            rate_input = torch.cat([hidden.float().mean((2,3,4)), b['global'][:, -1].float(), b['global'].float().mean(1)], 1)
            mu = F.softplus(self.rate_head(rate_input)) + 1e-6
            if self.aux == 'ACT':
                activity=b['activity'].float()
                # 最新日或窗口内曾有有效记录时才允许修正；全未知严格中性。
                gate=activity[:,:,5].amax(1,keepdim=True)
                delta=self.activity_rate(torch.cat([activity[:,-1],activity.mean(1)],1))
                mu=mu*torch.exp(gate*self.activity_rate_bound*torch.tanh(delta))
        Z, Y, X = self.shape
        shapes = {'XY':(Y,X), 'XZ':(Z,X), 'YZ':(Z,Y)}
        pools = {'XY':hidden.mean(2), 'XZ':hidden.mean(3), 'YZ':hidden.mean(4)}
        views = {}
        for k in VIEWS[:3]:
            logits = F.interpolate(self.heads[k](pools[k]).float(), size=shapes[k], mode='bilinear', align_corners=False)
            q = torch.softmax(logits.flatten(2), -1).reshape_as(logits)
            views[k] = mu[:, :, None, None]*q
        # 每个时间头的空间边缘来自两个空间投影的平均；并非声称恢复唯一四维场。
        margins = {'X':(views['XY'].sum(2)+views['XZ'].sum(2))/2,
                   'Y':(views['XY'].sum(3)+views['YZ'].sum(2))/2,
                   'Z':(views['XZ'].sum(3)+views['YZ'].sum(3))/2}
        pools = {'X':hidden.mean((2,3)), 'Y':hidden.mean((2,4)), 'Z':hidden.mean((3,4))}
        for axis, length in zip('XYZ', (X,Y,Z)):
            if self.projection == 'P6':
                a = F.interpolate(self.heads['T'+axis](pools[axis]).float(), size=length, mode='linear', align_corners=False)
                delta = self.time_residual_bound*torch.tanh(a.reshape(len(a),4,4,length))
                conditional = torch.softmax(self.time_prior.log()[None,:,:,None]+delta, dim=2)
            else:
                conditional = self.time_prior[None,:,:,None]
            views['T'+axis] = margins[axis][:,:,None,:]*conditional
        return views, mu


def deviance(a, y):
    a, y = a.float(), y.float()
    return a-y+torch.where(y>0, y*(y.clamp_min(1e-30).log()-a.clamp_min(1e-30).log()), torch.zeros_like(y))


def loss_components(views, mu, y):
    """每项返回 [batch, energy_band]；日总量在目标中只计一次。"""
    count = y['XY'].sum((2,3))
    day = deviance(mu, count)
    space, time, residual = [], [], []
    for k in VIEWS[:3]:
        q = views[k]/mu[:,:,None,None].clamp_min(1e-30)
        expected = count[:,:,None,None]*q
        space.append(deviance(expected, y[k]).sum((2,3))/(1+math.log(q.shape[-1]*q.shape[-2])))
    for k in VIEWS[3:]:
        r = views[k]/views[k].sum(2, keepdim=True).clamp_min(1e-30)
        time.append(deviance(y[k].sum(2,keepdim=True)*r, y[k]).sum((2,3))/(1+math.log(4)))
    marg = {k:[] for k in 'TXYZ'}
    for k in VIEWS:
        q = views[k]/mu[:,:,None,None].clamp_min(1e-30)
        row, col = AXES[k]
        marg[row].append(q.sum(3));marg[col].append(q.sum(2))
    for arrays in marg.values():
        for p, q in itertools.combinations(arrays, 2):
            m = (p+q)/2
            residual.append(.5*(p*(p.clamp_min(1e-30).log()-m.clamp_min(1e-30).log()) + q*(q.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())).sum(-1))
    return {'day':day, 'space':sum(space)/3, 'time':sum(time)/3, 'consistency':sum(residual)/len(residual)}


def objective(parts, means, cfg, temporal=True):
    scale = means.float().clamp_min(.05)[None]
    task = (parts['day'] + cfg['space_weight']*parts['space'] + (cfg['time_weight']*parts['time'] if temporal else 0))/scale
    # JS 已是无量纲，不再除以稀有高能均值；各能级平等参与。
    return task + cfg['consistency_weight']*parts['consistency']


def training_loss(model, b, y, means, cfg, cast):
    with cast():
        views, mu = model(b)
    parts = loss_components(views, mu, y)
    return objective(parts, means, cfg, model.projection=='P6').mean(1), parts
