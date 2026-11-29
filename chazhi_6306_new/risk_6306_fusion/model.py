"""ConvLSTM with stable nested exceedance logits; equal marginal BCE losses."""
import torch
from torch import nn


def nested_logits(raw):
    log_q = torch.nn.functional.logsigmoid(raw).cumsum(dim=1)
    # log(1-exp(log_q)) using a stable branch; clamp only floating-point saturation.
    log_q = torch.clamp(log_q, max=-torch.finfo(raw.dtype).eps)
    log_one_minus = torch.where(log_q < -0.6931471805599453,
                               torch.log1p(-torch.exp(log_q)),
                               torch.log(-torch.expm1(log_q)))
    return log_q-log_one_minus


class ConvLSTM(nn.Module):
    def __init__(self, channels, hidden=16, prevalence=(.001, .0002, .0001), task='ordinal'):
        super().__init__()
        if task not in ['ordinal', 'high']:
            raise ValueError(task)
        self.task, self.hidden = task, hidden
        self.gates = nn.Conv2d(channels+hidden, 4*hidden, 3, padding=1)
        self.head = nn.Conv2d(hidden, len(prevalence) if task == 'ordinal' else 1, 1)
        p = torch.tensor(prevalence, dtype=torch.float32)
        if (p[1:] > p[:-1]).any():
            raise ValueError('Prevalences must be nested')
        conditional = torch.cat([p[:1], p[1:]/p[:-1].clamp_min(1e-7)]) if task == 'ordinal' else p[-1:]
        nn.init.normal_(self.head.weight, std=.01)
        with torch.no_grad():
            self.head.bias.copy_(torch.logit(conditional.clamp(1e-6, 1-1e-6)))

    def forward(self, x):
        b, t, _, h, w = x.shape
        hx = x.new_zeros(b, self.hidden, h, w)
        cx = torch.zeros_like(hx)
        for j in range(t):
            i, f, o, g = self.gates(torch.cat([x[:, j], hx], dim=1)).chunk(4, 1)
            cx = f.sigmoid()*cx+i.sigmoid()*g.tanh()
            hx = o.sigmoid()*cx.tanh()
        raw = self.head(hx)
        return nested_logits(raw) if self.task == 'ordinal' else raw
