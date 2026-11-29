"""Read-only migrated spatial runtime. There is deliberately no training API."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
from triview_joint_field import ACTIVE, GridGeometry, normalized_coordinates
from xy_clean_legacy_protocol import load_history_data,history_frames,build_mining_conditions,XYModel,state_from_old_grid,valid_days
from vertical_projection_baseline import load_projection_data,history_frames as vertical_frames,project_mining_conditions,VerticalProjectionModel
from vertical_mining_ablation import borehole170_proxy,load_borehole170_layers

PARENT=ROOT/'imported_results/parent_spatial_models/checkpoints'
JOINT=ROOT/'imported_results/triview_joint_field_v1/checkpoints'

def source_paths(seed):
    return (PARENT/f'XY_seed{seed}_best.pt',PARENT/f'XZ_seed{seed}_best.pt',PARENT/f'YZ_seed{seed}_best.pt')

class MigratedTriViewModel(nn.Module):
    def __init__(self,arm,seed,device):
        super().__init__(); self.arm=arm
        cp=torch.load(JOINT/f'{arm}_seed{seed}_best.pt',map_location='cpu',weights_only=False)
        from triview_joint_field import JointFieldDecoder
        self.decoder=JointFieldDecoder(arm); self.views=nn.ModuleDict()
        for on,name,path in zip(ACTIVE[arm],('xy','xz','yz'),source_paths(seed)):
            if not on: continue
            q=torch.load(path,map_location='cpu',weights_only=False)
            m=XYModel(True) if name=='xy' else VerticalProjectionModel()
            st=state_from_old_grid(q['state_dict'],True) if name=='xy' and seed==42 else q['state_dict']
            m.load_state_dict(st); self.views[name]=m
        self.load_state_dict(cp['model']); self.to(device); self.eval()
    def features(self,b):
        out=[]
        for name in ('xy','xz','yz'):
            if name not in self.views: out.append(None); continue
            seq,mine=b[name]; m=self.views[name]; out.append(F.silu(m.fusion(torch.cat((m.history(seq),mine),1))))
        return tuple(out)
    def forward(self,b,static,chunk=5): return self.decoder.log_mass(self.features(b),*static,chunk,False)

def context():
    xy=load_history_data(); xz=load_projection_data('XZ'); yz=load_projection_data('YZ')
    assert np.array_equal(xy.days,xz.days) and np.array_equal(xy.days,yz.days)
    xf,_,_=history_frames(xy); mine,_,_=build_mining_conditions(xy); vf={}
    for name,d in [('xz',xz),('yz',yz)]: vf[name],_,_=vertical_frames(d)
    pm={'xz':project_mining_conditions(mine,'XZ',len(xz.z_edges)-1),'yz':project_mining_conditions(mine,'YZ',len(yz.z_edges)-1)}
    geo=GridGeometry(xy.x_edges,xy.y_edges,xz.z_edges); gz=borehole170_proxy(xz.z_edges,np.array([0.,1.]),load_borehole170_layers())[:,:,0]
    return {'xy':xy,'xf':xf,'mine':mine,'vf':vf,'pm':pm,'geo':geo,'gz':gz}

def static(ctx,dev):
    g=ctx['geo']; return (torch.as_tensor(ctx['gz'],device=dev),torch.as_tensor(normalized_coordinates(g),device=dev),torch.as_tensor(np.log(g.volume),device=dev))

def one_batch(ctx,day,active,dev):
    win=np.arange(day-9,day); out={}
    if active[0]: out['xy']=(torch.as_tensor(ctx['xf'][win][None],device=dev),torch.as_tensor(ctx['mine'][day:day+1],device=dev))
    if active[1]: out['xz']=(torch.as_tensor(ctx['vf']['xz'][win][None],device=dev),torch.as_tensor(ctx['pm']['xz'][day:day+1],device=dev))
    if active[2]: out['yz']=(torch.as_tensor(ctx['vf']['yz'][win][None],device=dev),torch.as_tensor(ctx['pm']['yz'][day:day+1],device=dev))
    return out
