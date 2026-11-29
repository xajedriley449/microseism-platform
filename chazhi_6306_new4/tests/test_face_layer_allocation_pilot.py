import numpy as np,torch
from face_layer_allocation_pilot import *

def test_zero_residual_and_cross_layer_nonuniform_z():
 ze=np.array([0.,5.,9.,14.]);layers={"L18":(7.,2.),"L19":(2.,1.),"L20":(1.,0.),"L08":(14.,12.),"L09":(12.,10.),"L10":(10.,7.)}
 f=z_group_fractions(ze,layers);assert np.allclose(f.sum(0),1);q=torch.arange(1,13,dtype=torch.float64).reshape(3,2,2);q/=q.sum();qn,w,wn=redistribute(q,f,torch.zeros(3,dtype=torch.float64));assert torch.equal(qn,q);assert torch.allclose(w,wn)

def test_gradient_and_zero_mass_handling():
 q=torch.tensor([[[.2]],[[.8]]]);f=torch.tensor([[1.,0.],[0.,1.],[0.,0.]])
 r=torch.zeros(3,requires_grad=True);qn,w,wn=redistribute(q,f,r);(-torch.log(qn[0,0,0])).backward();assert torch.isfinite(r.grad).all();assert wn[2]==0