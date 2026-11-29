"""冻结隐藏状态下的XY融合分支拆解与描述性条纹指标。"""
import numpy as np, torch
from torch.nn import functional as F

CONFIGS=("full","remove_xz","remove_yz","remove_both","fxy_only")

def split_fusion(model,fxy,fxz,fyz):
    b,_,Y,X=fxy.shape
    ax=torch.einsum('kz,bczx->bckx',model.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1)
    ay=torch.einsum('kz,bczy->bcky',model.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X)
    w=model.fuse.weight
    qxy=F.conv2d(fxy,w[:,:4],None);qx=F.conv2d(ax,w[:,4:20],None);qy=F.conv2d(ay,w[:,20:36],None)
    return ax,ay,qxy,qx,qy,model.fuse.bias[None,:,None,None]

def intervention_logp(model,fxy,qxy,qx,qy,bias):
    v=model.valid[None,None];pre={
      'full':qxy+qx+qy+bias,'remove_xz':qxy+qy+bias,
      'remove_yz':qxy+qx+bias,'remove_both':qxy+bias}
    fs={k:(fxy+F.silu(q))*v for k,q in pre.items()};fs['fxy_only']=fxy*v
    out={}
    for k,f in fs.items():
        logits=F.conv2d(f.float(),model.spatial.weight.float(),model.spatial.bias.float())+model.log_area[None,None]
        out[k]=F.log_softmax(logits.masked_fill(~v,-torch.inf).flatten(2),2).reshape_as(f)
    return out

def stripe_stats(logp,valid):
    a=np.where(valid,np.asarray(logp,float),np.nan);center=a-np.nanmean(a)
    row=np.nanmean(center,axis=1);col=np.nanmean(center,axis=0)
    rr=np.broadcast_to(row[:,None],a.shape);cc=np.broadcast_to(col[None,:],a.shape)
    total=np.nanmean(center**2)
    return {'row_variance_fraction':float(np.nanmean(rr**2)/total) if total>0 else 'NA',
            'column_variance_fraction':float(np.nanmean(cc**2)/total) if total>0 else 'NA',
            'interaction_residual_fraction':float(np.nanmean((center-rr-cc)**2)/total) if total>0 else 'NA'}

def area_mask(p,area,fraction):
    ids=np.flatnonzero(area>0);order=ids[np.argsort(-(p.flat[ids]/area.flat[ids]),kind='stable')]
    n=np.searchsorted(np.cumsum(area.flat[order]),fraction*area.sum(),'left')+1;m=np.zeros(area.size,bool);m[order[:n]]=1
    return m.reshape(area.shape)
