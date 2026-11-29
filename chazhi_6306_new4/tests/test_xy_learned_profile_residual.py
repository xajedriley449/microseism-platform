from __future__ import annotations

import copy
import torch
from torch.nn import functional as F

from src.xy_learned_profile_residual import LearnedProfileResidual, SharedAxisAttention, clone_shared_initial_state


def sample(batch=2, y=5, x=7, z=4):
    torch.manual_seed(3)
    fxy = torch.randn(batch, 16, y, x)
    fxz = torch.randn(batch, 16, z, x)
    fyz = torch.randn(batch, 16, z, y)
    lp = F.log_softmax(torch.randn(batch, y*x), 1).reshape(batch, y, x)
    zc = torch.linspace(-1, 1, z)
    dz = torch.tensor([5., 5., 5., 0.93])[:z]
    return fxy, fxz, fyz, lp, zc, dz


def test_epoch0_equals_p_and_probability_conserved():
    args = sample()
    for arm in ("R0", "RX", "RXY"):
        q = LearnedProfileResidual(arm)(*args)
        assert torch.equal(q, args[3])
        assert torch.allclose(q.exp().sum((1, 2)), torch.ones(len(q)))


def test_shared_axis_and_disabled_branches():
    args = list(sample())
    models = clone_shared_initial_state(7)
    for model in models.values():
        with torch.no_grad():
            model.out.weight.fill_(0.2)
    r0 = models["R0"](*args)
    args2 = copy.deepcopy(args); args2[1].add_(100); args2[2].sub_(100)
    assert torch.equal(r0, models["R0"](*args2))
    rx = models["RX"](*args); args2[1] = args[1];
    assert torch.equal(rx, models["RX"](*args2))  # YZ扰动不影响RX


def test_last_z_thickness_changes_attention():
    fxy, fxz, _, _, zc, dz = sample(batch=1)
    att = SharedAxisAttention()
    a = att(fxy, fxz, zc, dz, "x", 2)
    b = att(fxy, fxz, zc, torch.ones_like(dz)*5, "x", 2)
    assert not torch.allclose(a, b)


def test_chunk_dense_equivalent_forward_and_gradient():
    fxy, fxz, _, _, zc, dz = sample(batch=1)
    a = SharedAxisAttention(); b = copy.deepcopy(a)
    xa = fxy.clone().requires_grad_(); xb = fxy.clone().requires_grad_()
    ya = a(xa, fxz, zc, dz, "x", 1); yb = b(xb, fxz, zc, dz, "x", fxy.shape[-2])
    assert torch.allclose(ya, yb, atol=1e-6)
    ya.sum().backward(); yb.sum().backward()
    assert torch.allclose(xa.grad, xb.grad, atol=1e-6)
    assert all(torch.allclose(pa.grad, pb.grad, atol=1e-6) for pa, pb in zip(a.parameters(), b.parameters()))


def test_only_head_updates_and_upstream_receives_gradient_after_first_step():
    args = sample(); model = LearnedProfileResidual("RXY"); opt = torch.optim.SGD(model.parameters(), .1)
    loss = -model(*args)[:, 2, 3].mean(); loss.backward()
    assert model.out.weight.grad.abs().sum() > 0
    assert model.conv.weight.grad.abs().sum() == 0
    opt.step(); opt.zero_grad(); (-model(*args)[:, 2, 3].mean()).backward()
    assert model.conv.weight.grad.abs().sum() > 0 and model.xz.query.weight.grad.abs().sum() > 0


def test_future_target_is_not_an_input_and_resume_state_is_exact():
    assert "target" not in LearnedProfileResidual.forward.__code__.co_varnames[:8]
    args = sample(); a = LearnedProfileResidual("RX"); oa = torch.optim.Adam(a.parameters(), .01)
    def step(m, o): o.zero_grad(); z=-m(*args)[:, 1, 1].mean(); z.backward(); o.step()
    step(a, oa); snap=(copy.deepcopy(a.state_dict()), copy.deepcopy(oa.state_dict())); step(a, oa)
    b=LearnedProfileResidual("RX"); ob=torch.optim.Adam(b.parameters(),.01); b.load_state_dict(snap[0]); ob.load_state_dict(snap[1]); step(b,ob)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
