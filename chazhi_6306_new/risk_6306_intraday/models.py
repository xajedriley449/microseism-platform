"""Add three equal-capacity clock-space branches to the same common field."""
import torch
from torch import nn
from ._compat._frozen.train import build_model
from ._compat._frozen._snapshot._legacy._vendor.model import HistoryEncoder, project_field
from ._compat._frozen._snapshot._legacy.common import state_digest
from .features import KEYS


class IntradayNet(nn.Module):
    def __init__(self, base, hidden, seed):
        super().__init__()
        self.base = base
        # Preserve the original initialization stream and base parameters.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed)+20000)
            self.clock_encoders = nn.ModuleDict({k:HistoryEncoder(hidden) for k in KEYS})
            self.clock_heads = nn.ModuleDict({k:nn.Conv2d(hidden,1,1) for k in KEYS})
            for head in self.clock_heads.values():
                nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

    def forward(self, x, return_field=False):
        # Byte-identical base architecture equations before the added logits.
        m = self.base.base
        xy,xz,yz = [m.encoders[k](x[k]) for k in ('xy','xz','yz')]
        b,_,ny,nx = xy.shape
        fx = xz.mean(2).unsqueeze(2).expand(-1,-1,ny,-1)
        fy = yz.mean(2).unsqueeze(3).expand(-1,-1,-1,nx)
        zprod = torch.einsum('bczx,bczy->bcyx',xz,yz)/m.z_bins
        h = m.fusion(torch.cat([xy,fx,fy,zprod],1))+self.base.engineering(x['aux'])
        logits = (m.xy_out(h).reshape(b,m.time_bins,m.z_bins,ny,nx)
                  +m.xz_out(xz).unsqueeze(3)+m.yz_out(yz).unsqueeze(4))/3
        clock = {k:self.clock_heads[k](self.clock_encoders[k](x[k]))[:,0] for k in KEYS}
        delta = (clock['tx'][:,:,None,None,:]+clock['ty'][:,:,None,:,None]
                 +clock['tz'][:,:,:,None,None])/3
        field = nn.functional.softplus(logits+m.rate_bias+delta)*m.volume_prior
        result = project_field(field)
        if return_field: result['field'] = field
        return result


def build(task, settings):
    base = build_model(task['stage'],settings,task['seed'],task['train'],'engineering')
    if 'initial_state_sha256' in task and state_digest(base)!=task['initial_state_sha256']:
        raise ValueError('Original base initialization changed')
    return IntradayNet(base, settings['hidden'], task['seed'])
