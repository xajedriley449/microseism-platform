from __future__ import annotations

import copy
import torch
from torch.nn import functional as F

from src.xy_xz_bidirectional import AxisExchange, XYXZBidirectional, shared_initial_models


def sample(batch=2, y=5, z=4, x=7):
    torch.manual_seed(8)
    fxy=torch.randn(batch,16,y,x); fxz=torch.randn(batch,16,z,x)
    pxy=F.log_softmax(torch.randn(batch,y*x),1).reshape(batch,y,x)
    pxz=F.log_softmax(torch.randn(batch,z*x),1).reshape(batch,z,x)
    yc=torch.linspace(-1,1,y); zc=torch.linspace(-1,1,z)
    dy=torch.ones(y)*5; dz=torch.tensor([5.,5.,5.,.93])[:z]
    return fxy,fxz,pxy,pxz,yc,zc,dy,dz


def test_epoch0_normalized_and_shared_initial_state():
    args=sample(); models=shared_initial_models(42)
    assert all(torch.equal(models['I'].state_dict()[k],models['B'].state_dict()[k]) for k in models['I'].state_dict())
    for model in models.values():
        xy,xz=model(*args)
        assert torch.allclose(xy,args[2],atol=2e-6) and torch.allclose(xz,args[3],atol=2e-6)
        assert torch.allclose(xy.exp().sum((1,2)),torch.ones(len(xy))) and torch.allclose(xz.exp().sum((1,2)),torch.ones(len(xz)))


def test_independent_context_ignores_other_view():
    args=list(sample()); m=XYXZBidirectional('I'); a=m(*args)
    args[0]=args[0]+100; args[1]=args[1]-100; b=m(*args)
    # 零初始化下先赋非零末层，使各自特征可影响自身，但跨视图仍隔离。
    with torch.no_grad(): m.xy_head.out.weight.fill_(.1); m.xz_head.out.weight.fill_(.1)
    args=list(sample()); base=m(*args); args[1].add_(100); assert torch.equal(base[0],m(*args)[0])
    args=list(sample()); base=m(*args); args[0].add_(100); assert torch.equal(base[1],m(*args)[1])


def test_bidirectional_gradients_and_no_target_input():
    args=sample(); m=XYXZBidirectional('B');
    with torch.no_grad(): m.xy_head.out.weight.fill_(.1); m.xz_head.out.weight.fill_(.1)
    xy,xz=m(*args); (xy[:,1,1].mean()+xz[:,1,1].mean()).backward()
    assert m.xy_from_xz.query.weight.grad.abs().sum()>0 and m.xz_from_xy.query.weight.grad.abs().sum()>0
    assert 'target' not in XYXZBidirectional.forward.__code__.co_varnames[:10]


def test_chunk_dense_forward_gradient_and_last_width():
    target,source,*_=sample(batch=1); coord=torch.linspace(-1,1,source.shape[-2]); width=torch.tensor([5.,5.,5.,.93])
    a=AxisExchange(); b=copy.deepcopy(a); ta=target.clone().requires_grad_(); tb=target.clone().requires_grad_()
    ya=a(ta,source,coord,width,1); yb=b(tb,source,coord,width,target.shape[-2]); assert torch.allclose(ya,yb,atol=1e-6)
    ya.sum().backward(); yb.sum().backward(); assert torch.allclose(ta.grad,tb.grad,atol=1e-6)
    yc=a(target,source,coord,torch.ones_like(width)*5,1); assert not torch.allclose(ya.detach(),yc)