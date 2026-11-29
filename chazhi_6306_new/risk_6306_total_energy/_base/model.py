"""Same backbone, three daily XYZ bands, four fixed supervision/decoder arms."""
import hashlib
import math
import numpy as np
import torch
from torch import nn
from .data import LOWER

ARMS = ('count_fixed', 'energy_only', 'independent', 'coupled')


class HistoryEncoder(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__(); self.hidden = hidden
        self.gates = nn.Conv2d(channels + hidden, 4 * hidden, 3, padding=1)

    def forward(self, x):
        b, t, _, h, w = x.shape
        state = x.new_zeros((b, self.hidden, h, w)); cell = torch.zeros_like(state)
        for j in range(t):
            i, f, o, g = self.gates(torch.cat((x[:, j], state), 1)).chunk(4, 1)
            cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
            state = o.sigmoid() * cell.tanh()
        return state


class Backbone(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.encoders = nn.ModuleDict({k: HistoryEncoder(3, hidden) for k in ('xy', 'xz', 'yz')})
        self.fusion = nn.Sequential(nn.Conv2d(4 * hidden, hidden, 1), nn.Tanh())
        self.engineering = HistoryEncoder(7, hidden)
        self.engineering_out = nn.Conv2d(hidden, hidden, 1, bias=False)
        nn.init.zeros_(self.engineering_out.weight)

    def forward(self, x):
        xy, xz, yz = [self.encoders[k](x[k]) for k in ('xy', 'xz', 'yz')]
        _, _, ny, nx = xy.shape
        fx = xz.mean(2).unsqueeze(2).expand(-1, -1, ny, -1)
        fy = yz.mean(2).unsqueeze(3).expand(-1, -1, -1, nx)
        common_z = torch.einsum('bczx,bczy->bcyx', xz, yz) / xz.shape[2]
        h = self.fusion(torch.cat((xy, fx, fy, common_z), 1))
        available = (x['aux'][:, :, [2, 3, 6]].amax(dim=(1, 2)) > 0).unsqueeze(1)
        h = h + self.engineering_out(self.engineering(x['aux'])) * available
        return h, xz, yz


class Head(nn.Module):
    def __init__(self, hidden, nz):
        super().__init__(); self.nz = nz
        self.xy = nn.Conv2d(hidden, 3 * nz, 1)
        self.xz = nn.Conv2d(hidden, 3, 1)
        self.yz = nn.Conv2d(hidden, 3, 1)
        for layer in (self.xy, self.xz, self.yz):
            nn.init.normal_(layer.weight, std=.01); nn.init.zeros_(layer.bias)

    def forward(self, features):
        h, xz, yz = features; b, _, ny, nx = h.shape
        return (self.xy(h).reshape(b, 3, self.nz, ny, nx)
                + self.xz(xz).unsqueeze(3) + self.yz(yz).unsqueeze(4)) / 3


def inverse_softplus(x):
    x = np.maximum(np.asarray(x, dtype=float), 1e-8)
    return x + np.log(-np.expm1(-x))


class Network(nn.Module):
    def __init__(self, stage, stats, arm, hidden, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed); self.backbone = Backbone(hidden)
            torch.manual_seed(seed + 1000)
            if arm != 'energy_only':
                self.count_head = Head(hidden, stage.volume.shape[0])
                self.count_bias = nn.Parameter(torch.tensor(inverse_softplus(stats['mean_daily_count']), dtype=torch.float32))
            torch.manual_seed(seed + 2000)
            if arm != 'count_fixed':
                self.second_head = Head(hidden, stage.volume.shape[0])
                if arm == 'coupled':
                    ratio = np.asarray(stats['mark_mean_J']) / LOWER
                    u = np.clip((ratio[:2] - 1) / 9, 1e-6, 1-1e-6)
                    bias = np.r_[np.log(u / (1-u)), inverse_softplus(ratio[2:] - 1)]
                else:
                    bias = inverse_softplus(np.asarray(stats['mean_daily_energy_J']) / LOWER)
                self.second_bias = nn.Parameter(torch.tensor(bias, dtype=torch.float32))
        volume = torch.as_tensor(stage.volume, dtype=torch.float32)
        self.register_buffer('prior', (volume / volume.sum())[None, None])
        self.register_buffer('lower', torch.tensor(LOWER, dtype=torch.float32).reshape(1, 3, 1, 1, 1))
        self.register_buffer('mark_mean', torch.tensor(stats['mark_mean_J'], dtype=torch.float32).reshape(1, 3, 1, 1, 1))

    def forward(self, x):
        features = self.backbone(x); result = {}
        if self.arm != 'energy_only':
            rate = nn.functional.softplus(self.count_head(features) + self.count_bias[None, :, None, None, None]) * self.prior
            result['count'] = rate
        if self.arm == 'count_fixed':
            result['energy'] = rate * self.mark_mean
        else:
            logits = self.second_head(features) + self.second_bias[None, :, None, None, None]
            if self.arm == 'coupled':
                ratio = torch.cat((1 + 9 * logits[:, :2].sigmoid(), 1 + nn.functional.softplus(logits[:, 2:])), 1)
                result['energy'] = rate * self.lower * ratio
            else:
                result['energy'] = nn.functional.softplus(logits) * self.prior * self.lower
        return result


def state_digest(module):
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
