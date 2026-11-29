from __future__ import annotations

import copy
import torch
from torch.nn import functional as F

from src.xy_xz_adapter_fusion import AxisExchange, XYXZAdapterFusion, shared_initial_models


def sample(batch=2, y=5, z=4, x=7):
    torch.manual_seed(8)
    fxy=torch.randn(batch,16,y,x); fxz=torch.randn(batch,16,z,x)
    pxy=F.log_softmax(torch.randn(batch,y*x),1).reshape(batch,y,x)
    pxz=F.log_softmax(torch.randn(batch,z*x),1).reshape(batch,z,x)
    yc=torch.linspace(-1,1,y); zc=torch.linspace(-1,1,z)
    dy=torch.ones(y)*5; dz=torch.tensor([5.,5.,5.,.93])[:z]
    return fxy,fxz,pxy,pxz,yc,zc,dy,dz


def _nonzero_heads(model):
    with torch.no_grad():
        model.xy_head.out.weight.fill_(.07)
        model.xz_head.out.weight.fill_(.09)


def _grad(loss, module):
    params=tuple(module.parameters())
    values=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
    return values, sum(float(v.abs().sum()) for v in values if v is not None)


def test_epoch0_shared_state_probability_and_parameter_counts():
    args=sample(); models=shared_initial_models(42)
    states=[m.state_dict() for m in models.values()]
    assert all(torch.equal(states[0][k],s[k]) for s in states[1:] for k in states[0])
    assert len({sum(p.numel() for p in m.parameters()) for m in models.values()}) == 1
    assert len({m.active_parameters() for m in models.values()}) == 3
    for model in models.values():
        xy,xz=model(*args)
        assert torch.equal(xy,args[2]) and torch.equal(xz,args[3])
        assert torch.allclose(xy.exp().sum((1,2)),torch.ones(len(xy)))
        assert torch.allclose(xz.exp().sum((1,2)),torch.ones(len(xz)))


def test_exact_gradient_semantics_after_nonzero_head_copy():
    args=sample()
    for arm in ("I","U","B"):
        m=XYXZAdapterFusion(arm); _nonzero_heads(m); xy,xz=m(*args)
        xya,xyav=_grad(xy[:,1,1].mean(),m.axy); xyb,xybv=_grad(xy[:,1,1].mean(),m.axz)
        xza,xzav=_grad(xz[:,1,1].mean(),m.axy); xzb,xzbv=_grad(xz[:,1,1].mean(),m.axz)
        assert xyav>0 and xzbv>0
        if arm == "I": assert all(v is None for v in xyb) and all(v is None for v in xza)
        if arm == "U": assert xybv>0 and all(v is None for v in xza)
        if arm == "B": assert xybv>0 and xzav>0
        for values in (xya,xyb,xza,xzb):
            assert all(v is None or torch.isfinite(v).all() for v in values)


def test_disabled_branch_perturbation_and_no_future_target_input():
    args=sample(); m=XYXZAdapterFusion("I"); _nonzero_heads(m); base=m(*args)
    with torch.no_grad():
        for p in m.xy_from_xz.parameters(): p.add_(100)
        for p in m.xz_from_xy.parameters(): p.sub_(100)
    now=m(*args); assert torch.equal(base[0],now[0]) and torch.equal(base[1],now[1])
    assert "target" not in XYXZAdapterFusion.forward.__code__.co_varnames[:12]


def test_source_target_axes_chunk_dense_gradient_and_last_width():
    target,source,*_=sample(batch=1); coord=torch.linspace(-1,1,source.shape[-2]); width=torch.tensor([5.,5.,5.,.93])
    a=AxisExchange(); b=copy.deepcopy(a); ta=target.clone().requires_grad_(); tb=target.clone().requires_grad_()
    ya=a(ta,source,coord,width,1); yb=b(tb,source,coord,width,target.shape[-2])
    assert ya.shape==(1,8,target.shape[-2],target.shape[-1]) and torch.allclose(ya,yb,atol=1e-6)
    ya.sum().backward();yb.sum().backward();assert torch.allclose(ta.grad,tb.grad,atol=1e-6)
    assert not torch.allclose(ya.detach(),a(target,source,coord,torch.ones_like(width)*5,1))


def test_checkpoint_state_roundtrip():
    m=XYXZAdapterFusion("U"); _nonzero_heads(m); state=copy.deepcopy(m.state_dict())
    n=XYXZAdapterFusion("U"); n.load_state_dict(state)
    a=m(*sample());b=n(*sample());assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1])