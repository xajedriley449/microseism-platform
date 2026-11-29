"""纯XY干净起点：结构性无采动N与完整采动P配对模型。"""
from __future__ import annotations

import copy
import torch
from torch import nn
from torch.nn import functional as F


class HistoryEncoder(nn.Module):
    """9帧AB/CD历史的卷积门控循环编码器（不是ConvLSTM）。"""
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(2, 8, 3, padding=1)
        self.gates = nn.Conv2d(16, 16, 3, padding=1)
        self.candidate = nn.Conv2d(16, 8, 3, padding=1)

    def forward(self, x):
        h = torch.zeros((len(x), 8, *x.shape[-2:]), device=x.device, dtype=x.dtype)
        for t in range(9):
            f = F.silu(self.stem(x[:, t]))
            r, z = self.gates(torch.cat([f, h], 1)).chunk(2, 1)
            r, z = r.sigmoid(), z.sigmoid()
            n = torch.tanh(self.candidate(torch.cat([f, r * h], 1)))
            h = (1 - z) * h + z * n
        return h


class XYNoMining(nn.Module):
    """N：计算图与接口均不含采动输入。"""
    model_id = "XY_no_mining"
    def __init__(self, history=None):
        super().__init__()
        self.history = history or HistoryEncoder()
        self.fusion = nn.Conv2d(8, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x, log_area):
        score = self.head(F.silu(self.fusion(self.history(x)))).squeeze(1).float() + log_area
        return F.log_softmax(score.flatten(1), 1).reshape_as(score)


class XYWithMining(nn.Module):
    """P：相同历史骨干，fusion额外接收既定20通道采动包。"""
    model_id = "XY_with_mining"
    def __init__(self, history=None):
        super().__init__()
        self.history = history or HistoryEncoder()
        self.fusion = nn.Conv2d(28, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x, mining, log_area):
        score = self.head(F.silu(self.fusion(torch.cat([self.history(x), mining], 1)))).squeeze(1).float() + log_area
        return F.log_softmax(score.flatten(1), 1).reshape_as(score)


def paired_models(seed: int):
    """建立共享参数逐张量一致、P新增采动权重为零的配对初始。"""
    torch.manual_seed(seed)
    n = XYNoMining()
    p = XYWithMining(copy.deepcopy(n.history))
    with torch.no_grad():
        p.fusion.weight.zero_()
        p.fusion.weight[:, :8].copy_(n.fusion.weight)
        p.fusion.bias.copy_(n.fusion.bias)
        p.head.load_state_dict(n.head.state_dict())
    return n, p


def shared_parameters_equal(n, p):
    pairs = [(n.history.state_dict()[k], p.history.state_dict()[k]) for k in n.history.state_dict()]
    pairs += [(n.fusion.weight, p.fusion.weight[:, :8]), (n.fusion.bias, p.fusion.bias),
              (n.head.weight, p.head.weight), (n.head.bias, p.head.bias)]
    return all(torch.equal(a, b) for a, b in pairs)


def event_sum_loss(logp, target):
    numerator = -(target.float() * logp).sum()
    denominator = target.sum()
    return numerator, denominator


def parameter_count(model):
    return sum(x.numel() for x in model.parameters())