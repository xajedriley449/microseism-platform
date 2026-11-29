"""共享四通道 ConvLSTM 与严格研究区掩膜泊松点过程损失。"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class EnergyConvLSTM(nn.Module):
    def __init__(self, hidden, initial_counts, area):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(4 + hidden, 4 * hidden, 3, padding=1)
        self.spatial = nn.Conv2d(hidden, 4, 1)
        self.total = nn.Linear(hidden * 2, 4)
        area = torch.as_tensor(area, dtype=torch.float32)
        self.register_buffer("valid", area > 0)
        self.register_buffer("log_area", torch.where(area > 0, area.log(), torch.zeros_like(area)))
        nn.init.zeros_(self.total.weight)
        # 第 0 轮位置候选严格等于有效面积均匀先验，而不是随机空间场。
        nn.init.zeros_(self.spatial.weight)
        nn.init.zeros_(self.spatial.bias)
        bias = [math.log(math.expm1(max(float(v), 1e-6))) if v < 20 else float(v)
                for v in initial_counts]
        with torch.no_grad():
            self.total.bias.copy_(torch.tensor(bias))

    def forward(self, sequence):
        batch, _, _, height, width = sequence.shape
        h = sequence.new_zeros(batch, self.hidden, height, width)
        c = torch.zeros_like(h)
        valid = self.valid[None, None]
        for frame in sequence.unbind(1):
            gates = self.gates(torch.cat((frame, h), 1))
            i, f, o, g = gates.chunk(4, 1)
            c = (torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)) * valid
            h = torch.sigmoid(o) * torch.tanh(c) * valid
        denominator = valid.sum((-2, -1)).clamp_min(1)
        mean = h.sum((-2, -1)) / denominator
        maximum = h.masked_fill(~valid, -torch.inf).amax((-2, -1))
        mu = F.softplus(self.total(torch.cat((mean, maximum), 1))) + 1e-8
        logits = self.spatial(h) + self.log_area[None, None]
        logits = logits.masked_fill(~valid, -torch.inf)
        logp = F.log_softmax(logits.flatten(2), dim=2).reshape_as(logits)
        return mu, logp


class EnergyConvLSTMCountHeadV2(nn.Module):
    """保留原编码器/空间头，仅将总量头改为历史率基线上的乘性修正。"""
    def __init__(self, hidden, area):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(4 + hidden, 4 * hidden, 3, padding=1)
        self.spatial = nn.Conv2d(hidden, 4, 1)
        self.total_hidden = nn.Linear(hidden * 2 + 12, 32)
        self.total_out = nn.Linear(32, 4)
        area = torch.as_tensor(area, dtype=torch.float32)
        self.register_buffer("valid", area > 0)
        self.register_buffer("log_area", torch.where(area > 0, area.log(), torch.zeros_like(area)))
        nn.init.zeros_(self.spatial.weight)
        nn.init.zeros_(self.spatial.bias)
        nn.init.zeros_(self.total_out.weight)
        nn.init.zeros_(self.total_out.bias)

    def forward(self, sequence, history_log1p, base_rate):
        batch, _, _, height, width = sequence.shape
        h = sequence.new_zeros(batch, self.hidden, height, width)
        c = torch.zeros_like(h)
        valid = self.valid[None, None]
        for frame in sequence.unbind(1):
            gates = self.gates(torch.cat((frame, h), 1))
            i, f, o, g = gates.chunk(4, 1)
            c = (torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)) * valid
            h = torch.sigmoid(o) * torch.tanh(c) * valid
        denominator = valid.sum((-2, -1)).clamp_min(1)
        mean = h.sum((-2, -1)) / denominator
        maximum = h.masked_fill(~valid, -torch.inf).amax((-2, -1))
        # 总量的 log/exp/MLP 显式使用 float32，即使外层启用 AMP。
        with torch.cuda.amp.autocast(enabled=False):
            total_input = torch.cat((mean.float(), maximum.float(), history_log1p.float()), 1)
            delta = self.total_out(F.silu(self.total_hidden(total_input)))
            mu = torch.exp(torch.log(base_rate.float()) + delta)
        if not torch.isfinite(mu).all():
            raise FloatingPointError("总量头产生非有限 mu")
        logits = self.spatial(h) + self.log_area[None, None]
        logits = logits.masked_fill(~valid, -torch.inf)
        logp = F.log_softmax(logits.flatten(2), dim=2).reshape_as(logits)
        return mu, logp


def energy_poisson_terms(mu, logp, observed):
    """逐日逐组 L=mu-Nlogmu-sum(y log p)，省略阶乘常数。"""
    n = observed.flatten(2).sum(2)
    count = mu - n * mu.log()
    # 掩膜外 logp=-inf，但 y=0；直接相乘会出现 0*-inf，因此只取正观测格。
    position = torch.where(observed > 0, -observed * logp, torch.zeros_like(observed)).flatten(2).sum(2)
    return count, position
