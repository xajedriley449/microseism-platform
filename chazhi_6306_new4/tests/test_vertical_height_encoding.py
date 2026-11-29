import numpy as np,torch
from src.vertical_height_encoding import *

def test_encodings_conserve_and_keep_thin_layer():
    z=np.r_[np.arange(-659.61,-288.68,5.),-288.68];z=np.sort(z)
    for L in (equal_intervals(),geology_intervals()):
        f=encode_height(z,L);assert f.shape==(16,75);assert np.allclose(f[:15].sum(0),1);assert abs(f[15]).max()<=1
    assert abs(geology_intervals()[13]['top_z_m']-geology_intervals()[13]['bottom_z_m']-.61)<1e-9

def test_analytic_within_interval_coordinate():
    L=[{'layer':str(i),'bottom_z_m':i,'top_z_m':i+1} for i in range(15)]
    q=encode_height(np.array([0.25,.75]),L);assert q[0,0]==1 and np.isclose(q[15,0],0)

def test_expanded_initial_is_fair_and_gradient_reaches_new_channels():
    a,base,h=expanded_initial(42);b,_,h2=expanded_initial(42);assert h==h2 and state_sha256(a.state_dict())==state_sha256(b.state_dict())
    assert sum(p.numel() for p in a.parameters())==10001
    with torch.no_grad():a.head.weight.fill_(1)
    x=torch.randn(2,9,2,5,5);c=torch.randn(2,36,5,5);la=torch.zeros(5,5);(-a(x,c,la)[:,0,0].sum()).backward()
    assert a.fusion.weight.grad[:,28:].abs().sum()>0