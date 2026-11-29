import numpy as np
from src.vertical_mining_ablation import z_w1_center,borehole170_proxy,matched_zero_conditions

def test_center_w1_nonuniform_and_identity():
    z=np.array([0.,5.,10.,10.93])
    assert z_w1_center([1,0,0],[0,1,0],z)==5.
    assert np.isclose(z_w1_center([0,1,0],[0,0,1],z),2.965)
    assert z_w1_center([.2,.3,.5],[.2,.3,.5],z)==0

def test_borehole170_proxy_conservation_and_thin_layer():
    z=np.r_[np.arange(-659.61,-288.68,5.),-288.68];h=np.arange(0,20,5.)
    f=borehole170_proxy(z,h)
    assert f.shape==(16,75,3) and np.allclose(f.sum(0),1)
    assert f[13].sum()>0 # L19厚0.61m不能丢失
    assert np.all(f[-1]>=0) # unknown显式保留；本Z域恰被L06-L20完整覆盖时可为0

def test_zero_conditions():
    q=matched_zero_conditions((2,20,3,4));assert q.dtype==np.float16 and not q.any()