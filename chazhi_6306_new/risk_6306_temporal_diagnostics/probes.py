"""Frozen-network interventions. They diagnose dependence, not retrained-model benefit."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT/'risk_6306_rotated'))
import prepare_rotated as prep
from rotated_network import RotatedNet
TEMPORAL=('tx','ty','tz')
SPATIAL=('xy','xz','yz')


class ProbeNet(RotatedNet):
    """Identical weights and default forward; exposed intermediate encoders for probes."""
    def encode(self,x):
        return {**{k:self.spatial[k](x[k]) for k in SPATIAL},
                **{k:self.temporal[k](x[k]) for k in TEMPORAL}}

    def decode(self,e,mute=()):
        xy,xz,yz=[e[k] for k in SPATIAL];_,_,ny,nx=xy.shape
        fx=xz.mean(2).unsqueeze(2).expand(-1,-1,ny,-1)
        fy=yz.mean(2).unsqueeze(3).expand(-1,-1,-1,nx)
        common_z=torch.einsum('bczx,bczy->bcyx',xz,yz)/xz.shape[2]
        t={k:torch.zeros_like(e[k]) if k in mute else e[k] for k in TEMPORAL}
        tx=t['tx'].unsqueeze(2).expand(-1,-1,ny,-1)
        ty=t['ty'].unsqueeze(3).expand(-1,-1,-1,nx)
        tz=t['tz'].mean(2)[:,:,None,None].expand(-1,-1,ny,nx)
        h=self.fusion(torch.cat([xy,fx,fy,common_z,tx,ty,tz],1))
        return self.cell_head(h),self.day_head((h*self.pool_area[None,None]).sum((2,3))).squeeze(1)


def cases(repeats=3):
    out=[dict(name='baseline',kind='none',axes=[],repeat=0)]
    for axes in [('tx',),('ty',),('tz',),TEMPORAL]:
        suffix='_'.join(axes)
        for kind in ['input_zero','feature_zero','reverse','time_mean']:
            out.append(dict(name=kind+'_'+suffix,kind=kind,axes=list(axes),repeat=0))
    out.append(dict(name='reverse_all_views',kind='reverse',axes=list(SPATIAL+TEMPORAL),repeat=0))
    for r in range(repeats):
        for axes,name in [(TEMPORAL,'shuffle_temporal'),(SPATIAL+TEMPORAL,'shuffle_all_views')]:
            out.append(dict(name=name,kind='shuffle',axes=list(axes),repeat=r))
    return out


def historical_permutations(ids,repeat):
    # Same mapping for the same target/repeat across branches, checkpoints and batch sizes.
    return np.stack([np.random.default_rng(np.random.SeedSequence([6306,int(i),int(repeat)])).permutation(10) for i in ids])


def transform(x,case,ids):
    out=dict(x);kind=case['kind']
    if kind in ['none','feature_zero']:return out
    perm=historical_permutations(ids,case['repeat']) if kind=='shuffle' else None
    for key in case['axes']:
        a=x[key];tdim=1 if key in SPATIAL else 2
        if kind=='input_zero':out[key]=torch.zeros_like(a)
        elif kind=='reverse':out[key]=a.flip(tdim)
        elif kind=='time_mean':out[key]=a.mean(tdim,keepdim=True).expand_as(a)
        elif kind=='shuffle':
            index=torch.as_tensor(perm,dtype=torch.long,device=a.device)
            shape=[len(ids)]+[1]*(a.ndim-1);shape[tdim]=10
            out[key]=torch.gather(a,tdim,index.reshape(shape).expand_as(a))
        else:raise ValueError('Unknown intervention: '+kind)
    return out


def intervention(model,x,encoded,case,ids):
    if case['kind']=='feature_zero':return model.decode(encoded,case['axes'])
    if case['kind']=='none':return model.decode(encoded)
    altered=transform(x,case,ids);enc=dict(encoded)
    for key in case['axes']:
        enc[key]=(model.spatial[key] if key in SPATIAL else model.temporal[key])(altered[key])
    return model.decode(enc)


def input_audit(views,audit,arr):
    """Reconstruct physical marginals AFTER undoing each view's normalization."""
    raw={}
    for k,a in views.items():
        s=np.asarray(audit['scales'][k]);raw[k]=np.expm1(a.astype(np.float64)*s.reshape((1,3)+(1,)*(a.ndim-2)))
    mass=raw['xy']*arr['cell_area_m2'][None,None]/10000.
    zx_area=np.outer(np.diff(audit['z_edges']),np.diff(arr['x_edges']))
    expected={'tx':mass.sum(2),'ty':mass.sum(3),'tz':(raw['xz']*zx_area[None,None]/10000.).sum(3)}
    result={}
    for k in TEMPORAL:
        np.testing.assert_allclose(raw[k],expected[k],rtol=5e-5,atol=5e-4,
                                   err_msg='Incorrect projection/normalization: '+k)
        result[k]=dict(shape=list(views[k].shape),max_abs_reconstruction_error=float(np.abs(raw[k]-expected[k]).max()),
            max_error_relative_to_channel_max=(np.abs(raw[k]-expected[k]).max(axis=(0,2))/np.maximum(raw[k].max(axis=(0,2)),1.)).tolist())
    dates=np.asarray(arr['dates'],dtype='datetime64[D]')
    if not np.all(np.diff(dates)==np.timedelta64(1,'D')):raise ValueError('Calendar is not continuous')
    result['meaning']='TX/TY/TZ are historical marginals of existing spatial histories, not independent new observations.'
    result['window']='Target D uses only D-10 through D-1; interventions never fetch another day.'
    return result


def activation_probe(model,views,ids,device):
    """Output derivatives are local sensitivity checks, not causal importance scores."""
    x={k:torch.from_numpy(v).to(device) for k,v in prep.original.window(views,ids,'six').items()}
    e=model.encode(x);cell,day=model.decode(e)
    gc=torch.autograd.grad(cell[:,0][:,model.active_mask].mean(1).sum(),[e[k] for k in TEMPORAL],retain_graph=True)
    gd=torch.autograd.grad(day.sum(),[e[k] for k in TEMPORAL])
    rows=[]
    for j,k in enumerate(TEMPORAL):
        a=e[k].detach();g1=gc[j].detach();g2=gd[j].detach()
        rows.append(dict(branch=k,input_rms=float(x[k].square().mean().sqrt()),activation_rms=float(a.square().mean().sqrt()),
            activation_saturation_fraction=float((a.abs()>.95).float().mean()),
            cell_gradient_rms=float(g1.square().mean().sqrt()),day_gradient_rms=float(g2.square().mean().sqrt()),
            cell_gradient_times_activation_abs=float((g1*a).abs().mean()),
            day_gradient_times_activation_abs=float((g2*a).abs().mean()),
            trainable_parameters=sum(p.numel() for p in model.temporal[k].parameters())))
    return rows
