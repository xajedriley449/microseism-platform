import sys, unittest
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from triplane_local_interaction import TriPlaneLocalInteraction,fast_peaks,KINDS
from run_fouryear_xyz_projection import StructuredXYZModel
from spatial_fidelity_review import peaks_gpu

def models(kind="additive_residual"):
    area=np.ones((3,4),np.float32);agg=np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],np.float32);z=np.ones(4)
    torch.manual_seed(3);base=StructuredXYZModel(area,np.ones(4,bool),np.ones(3,bool),np.ones(4,bool),agg,z)
    torch.manual_seed(3);new=TriPlaneLocalInteraction(area,np.ones(4,bool),np.ones(3,bool),np.ones(4,bool),agg,z,kind)
    return base,new
def inputs():
    torch.manual_seed(5);return (torch.randn(2,7,8,3,4),torch.randn(2,7,4,4,4),torch.randn(2,7,4,4,3),torch.randn(2,12),torch.ones(2,4))

class TestTriPlane(unittest.TestCase):
 def test_zero_residual_matches_and_counts(self):
  for kind in KINDS:
   base,new=models(kind);a=base(*inputs());b=new(*inputs())
   for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-7)
   self.assertEqual(sum(p.numel() for p in new.parameters())-sum(p.numel() for p in base.parameters()),256)
   self.assertEqual(sum(p.numel() for p in new.parameters()),sum(p.numel() for p in base.parameters())+256)
 def test_normalization_and_xy_change(self):
  _,m=models();q=inputs();
  with torch.no_grad():m.residual_weight.fill_(.4)
  mu,lxy,lrz=m(*q);p=(lxy[:,:,None]+lrz).exp();torch.testing.assert_close(p.sum((2,3,4)),torch.ones_like(mu),rtol=1e-5,atol=1e-6)
  self.assertGreater(float(lxy.std()),0)
 def test_residual_matches_direct_rank_reference(self):
  for kind in KINDS:
   _,m=models(kind);q=inputs();fxy=m.xy(q[0]);fxz=m.xz(q[1]);fyz=m.yz(q[2]);
   with torch.no_grad():m.residual_weight.copy_(torch.randn_like(m.residual_weight))
   got=m._residual(fxy,fxz,fyz);b,_,Y,X=fxy.shape;Z=fxz.shape[-2];a=(.5*torch.tanh(m.proj_xy(fxy))).reshape(b,4,4,Y,X);bx=(.5*torch.tanh(m.proj_xz(fxz))).reshape(b,4,4,Z,X);cy=(.5*torch.tanh(m.proj_yz(fyz))).reshape(b,4,4,Z,Y);ref=torch.zeros_like(got)
   for k in range(4):
    aa=a[:,:,k,None];bb=bx[:,:,k,:,None,:];cc=cy[:,:,k,:,:,None];term=aa+bb+cc if kind==KINDS[0] else (1+aa)*(1+bb)*(1+cc)-1;ref+=m.residual_weight[:,k][None,:,None,None,None]*term
   torch.testing.assert_close(got,ref,rtol=2e-6,atol=2e-6)
 def test_gradients(self):
  _,m=models("multiplicative_residual");mu,lxy,lrz=m(*inputs());(-lxy[0,0,0,0]-lrz[0,0,0,0,0]+mu.sum()).backward()
  self.assertGreater(float(m.residual_weight.grad.abs().sum()),0);self.assertEqual(float(m.proj_xy.weight.grad.abs().sum()),0)
  with torch.no_grad():m.residual_weight.fill_(.1)
  m.zero_grad();mu,lxy,lrz=m(*inputs());(-lxy[0,0,0,0]-lrz[0,0,0,0,0]+mu.sum()).backward();self.assertTrue(torch.isfinite(m.proj_xy.weight.grad).all());self.assertGreater(float(m.proj_xy.weight.grad.abs().sum()),0)
 def test_fast_peaks_equivalent(self):
  for seed in range(5):
   torch.manual_seed(seed);a=torch.rand(4,5,6);a[0,0,0]=a[0,0,1]=2
   v=torch.ones_like(a);x=torch.arange(6.);y=torch.arange(5.);z=torch.arange(4.)
   self.assertEqual(fast_peaks(a,v,x,y,z,nms=2),peaks_gpu(a,v,x,y,z,nms=2))
 def test_constant_has_no_peak(self):
  a=torch.ones(2,3,4);self.assertEqual(fast_peaks(a,torch.ones_like(a),torch.arange(4.),torch.arange(3.),torch.arange(2.)),[])

if __name__=="__main__":unittest.main()