import numpy as np
from src.height_memory_count import *

def test_preupdate_and_future_invariance():
    x=np.zeros((5,2));x[1,0]=2;m,q=causal_memory(x,[1,1]);assert m[0]==m[1]==0 and m[2]>0
    y=x.copy();y[4,1]=99;m2,q2=causal_memory(y,[1,1]);assert np.allclose(m[:4],m2[:4]) and np.allclose(q[:4],q2[:4])
def test_continuity_and_mass():
    x=np.array([[1,0],[0,0],[0,2]],float);m,q=causal_memory(x,[1,3]);assert m[1]>0 and np.allclose(q.sum(1),1)
def test_empty_prior():
    m,q=causal_memory(np.zeros((2,2)),[1,3]);assert np.allclose(q[0],[.25,.75])
def test_assignment_conservation():
    L=[{'bottom_z_m':-2,'top_z_m':-1},{'bottom_z_m':-3,'top_z_m':-2}];z=np.array([-1.5,-2.5]);a=assign_intervals(z,L);assert np.bincount(a,minlength=2).sum()==2
def test_standardization_no_future():
    x=np.arange(8).reshape(4,2);a,ma,sa,_=standardize_train(x,np.array([1,1,0,0],bool));y=x.copy();y[3]=999;b,mb,sb,_=standardize_train(y,np.array([1,1,0,0],bool));assert np.allclose(ma,mb) and np.allclose(sa,sb) and np.allclose(a[:2],b[:2])
def test_disabled_slots_zero():
    H=np.ones((2,38),np.float32);X=assemble('HM',H,np.ones(2),np.ones((2,15)),np.ones((2,15)));assert np.all(X[:,1:96]==0) and np.all(X[:,96:]==1)
def test_AB_strength_equal():
    x=np.array([[1,2],[0,1.]]);y=np.array([[3,0,0],[1,0,0.]]);a,_=causal_memory(x,[1,1]);b,_=causal_memory(y,[1,1,1]);assert np.allclose(a,b)
def test_joint_zero_and_repeated_cell_identity():
    import torch
    from src.multiview_count_head import joint_poisson_decomposition
    p=torch.tensor([.2,.8],dtype=torch.float64);n=torch.tensor([2.,1.],dtype=torch.float64);mu=torch.tensor(4.,dtype=torch.float64);direct=(mu*p-n*torch.log(mu*p)+torch.lgamma(n+1)).sum();assert torch.allclose(direct,joint_poisson_decomposition(mu,p,n));assert joint_poisson_decomposition(mu,p,torch.zeros(2,dtype=torch.float64))==mu