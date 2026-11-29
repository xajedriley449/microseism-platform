import numpy as np,torch
from src.multiview_count_head import *

def test_head_positive_and_shape():
    m=CountHead(2.); y=m(torch.zeros(4,134)); assert y.shape==(4,) and torch.all(y>0)
def test_pooling_and_disabled_slots():
    f=torch.arange(2*16*2*3,dtype=torch.float32).reshape(2,16,2,3);q=pooled_feature(f,np.ones((2,3)))
    x=assemble_features({'xy':q,'xz':q,'yz':q},torch.ones(2,38),(1,0,1));assert x.shape==(2,134) and torch.all(x[:,32:64]==0)
def test_joint_identity_repeated_cell_and_zero_day():
    p=torch.tensor([.2,.3,.5],dtype=torch.float64);n=torch.tensor([2.,0.,1.],dtype=torch.float64);mu=torch.tensor(4.,dtype=torch.float64)
    direct=(mu*p-n*torch.log(mu*p)+torch.lgamma(n+1)).sum(); assert torch.allclose(direct,joint_poisson_decomposition(mu,p,n),atol=1e-10)
    assert torch.allclose(joint_poisson_decomposition(mu,p,torch.zeros(3)),mu.double())
def test_factorized_integral():
    p=torch.rand(2,3,4);p/=p.sum();mu=torch.tensor(2.3);assert abs(float(factorized_lambda(mu,p).sum())-2.3)<1e-6