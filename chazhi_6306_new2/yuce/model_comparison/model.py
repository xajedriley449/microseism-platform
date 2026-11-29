"""七帧 ConvLSTM 与单日泊松计数解码器。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SupportNormalizedConv2d(nn.Module):
    """部分卷积：只按有支持的邻域归一化，不把空白格当成普通零值。"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.kernel_size = kernel_size
        self.padding = padding
        self.register_buffer("mask_kernel", torch.ones(1, 1, kernel_size, kernel_size))

    def forward(self, values, mask):
        support = F.conv2d(mask, self.mask_kernel, padding=self.padding)
        raw = self.conv(values * mask)
        bias = self.conv.bias.reshape(1, -1, 1, 1)
        normalized = (raw - bias) * (self.kernel_size ** 2 / support.clamp_min(1)) + bias
        valid = support > 0
        return normalized * valid, valid.to(values.dtype)


class ConvLSTMXY(nn.Module):
    def __init__(self, hidden, initial_count, use_advance=False,
                 recent_coefficient=0.0, advance_coefficient=0.0,
                 spatial_mode="dense"):
        super().__init__()
        self.hidden = hidden
        self.use_advance = use_advance
        self.spatial_mode = spatial_mode
        if spatial_mode == "dense":
            self.gates = nn.Conv2d(1 + hidden, 4 * hidden, 3, padding=1)
        elif spatial_mode == "partial":
            self.gates = SupportNormalizedConv2d(1 + hidden, 4 * hidden, 3, padding=1)
        else:
            raise ValueError(f"未知空间模式: {spatial_mode}")
        self.spatial = nn.Conv2d(hidden, 1, 1)
        self.total = nn.Linear(hidden * 2, 1)
        self.recent_rate_raw = nn.Parameter(
            torch.tensor(math.log(math.expm1(recent_coefficient)))
            if recent_coefficient > 0 else torch.tensor(-20.0))
        if use_advance:
            # 目标日进尺是全局条件，不伪造为空间栅格。FiLM 调制最终隐藏场，
            # 因而总量与位置分支均参与端到端反向传播。
            self.advance_film = nn.Linear(1, hidden * 2)
            nn.init.zeros_(self.advance_film.weight)
            nn.init.zeros_(self.advance_film.bias)
            # 显式非负总量支路。此前仅靠 FiLM 间接影响零初始化的总量头，
            # 在两个正推进训练日下几乎没有有效梯度。该支路仍与骨干共同训练。
            self.advance_rate_raw = nn.Parameter(
                torch.tensor(math.log(math.expm1(advance_coefficient)))
                if advance_coefficient > 0 else torch.tensor(-20.0))
        # 在训练集日均次数附近初始化总量头。
        nn.init.zeros_(self.total.weight)
        nn.init.constant_(self.total.bias, math.log(math.expm1(initial_count))
                          if initial_count < 20 else initial_count)

    def forward(self, sequence, advance=None):
        batch, _, _, height, width = sequence.shape
        h = sequence.new_zeros(batch, self.hidden, height, width)
        c = torch.zeros_like(h)
        support_mask = sequence.new_zeros(batch, 1, height, width)
        for frame in sequence.unbind(dim=1):
            joined = torch.cat((frame, h), dim=1)
            if self.spatial_mode == "partial":
                frame_mask = (frame != 0).to(frame.dtype)
                joined_mask = torch.maximum(frame_mask, support_mask)
                gates, support_mask = self.gates(joined, joined_mask)
            else:
                gates = self.gates(joined)
            i, f, o, g = gates.chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            if self.spatial_mode == "partial":
                h = h * support_mask
                c = c * support_mask
        if self.use_advance:
            if advance is None:
                raise ValueError("启用采动条件时必须提供目标日进尺")
            condition = advance.reshape(batch, 1).to(dtype=h.dtype, device=h.device)
            scale, shift = self.advance_film(condition).chunk(2, dim=1)
            h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        summary = torch.cat((h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))), dim=1)
        daily_rate = F.softplus(self.total(summary).squeeze(1)) + 1e-8
        recent_daily = sequence[:, -1].flatten(1).sum(1) / 3
        daily_rate = daily_rate + F.softplus(self.recent_rate_raw) * recent_daily
        if self.use_advance:
            daily_rate = daily_rate + F.softplus(self.advance_rate_raw) * condition.squeeze(1)
        logits = self.spatial(h).flatten(1)
        log_position = F.log_softmax(logits, dim=1).reshape(batch, 1, height, width)
        return daily_rate, log_position


def poisson_terms(daily_rate, log_position, observed):
    """逐日 NLL，返回次数项与位置项。省略对模型无影响的阶乘常数。"""
    n = observed.flatten(1).sum(dim=1)
    count_loss = daily_rate - n * daily_rate.log()
    position_loss = -(observed * log_position).flatten(1).sum(dim=1)
    return count_loss, position_loss
