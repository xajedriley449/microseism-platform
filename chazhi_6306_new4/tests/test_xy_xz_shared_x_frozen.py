import numpy as np
import pytest

from src.xy_xz_shared_x_frozen import geometric_pool, nll_components, recompose


def sample():
    pxy=np.array([[[.10,.20],[.30,.40]],[[.25,.15],[.20,.40]]])
    pxz=np.array([[[.20,.10],[.30,.40]],[[.10,.30],[.20,.40]]])
    bxy=np.array([[[.15,.10],[.25,.50]],[[.20,.20],[.10,.50]]])
    bxz=np.array([[[.10,.20],[.40,.30]],[[.30,.10],[.20,.40]]])
    return pxy,pxz,bxy,bxz


def test_recomposition_identities_and_shared_x():
    fields, checks = recompose(*sample())
    assert checks["cx_xy_identity_max_abs"] < 1e-15
    assert checks["cz_xz_identity_max_abs"] < 1e-15
    assert checks["g_shared_x_max_abs"] < 1e-15
    for method in fields.values():
        for field in method.values():
            assert np.allclose(field.sum((-2,-1)), 1)
    # All shared-marginal replacements preserve P's conditional distributions.
    for method in ("G", "CX", "CZ", "BP"):
        for view in ("XY", "XZ"):
            p=fields["P"][view]; q=fields[method][view]
            assert np.allclose(p/p.sum(-2)[:,None,:], q/q.sum(-2)[:,None,:])


def test_nll_decomposition_uses_nonuniform_cell_width():
    p=np.array([[.1,.2],[.3,.4]])
    nx,nc,total=nll_components(p,0,1,3.,4.)
    assert total == pytest.approx(-np.log(.2/(3*4)))
    assert nx+nc == pytest.approx(total)


def test_support_handling_has_no_epsilon_fill():
    q=geometric_pool(np.array([[.5,.5,0.]]),np.array([[.2,.0,.8]]))
    assert np.array_equal(q,np.array([[1.,0.,0.]]))
    with pytest.raises(ValueError,match="common support"):
        geometric_pool(np.array([[1.,0.]]),np.array([[0.,1.]]))