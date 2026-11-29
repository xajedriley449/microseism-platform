import sys,unittest,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from xy_local_gated_spatial_head import LocalGatedXYModel

class Tests(unittest.TestCase):
 def model(self):return LocalGatedXYModel(np.ones((3,4)),np.ones(4,bool),np.ones(3,bool),np.ones(5,bool),np.ones((5,4))/5,np.ones(5))
 def inputs(self):return torch.randn(2,7,8,3,4),torch.randn(2,7,4,5,4),torch.randn(2,7,4,5,3),torch.randn(2,12),torch.ones(2,4)
 def test_zero_initial_residual_gate_and_mass(self):
  m=self.model();xy,xz,yz,h,b=self.inputs();mu,lxy,lrz=m(xy,xz,yz,h,b)
  with torch.no_grad():
   f=m.xy(xy);fx=m.xz(xz);fy=m.yz(yz);ax=torch.einsum('kz,bczx->bckx',m.agg,fx).reshape(2,16,4)[:,:,None,:].expand(-1,-1,3,-1);ay=torch.einsum('kz,bczy->bcky',m.agg,fy).reshape(2,16,3)[:,:,:,None].expand(-1,-1,-1,4);fs,gx,gy,r=m.spatial_features(f,ax,ay)
  torch.testing.assert_close(gx,torch.full_like(gx,.5));torch.testing.assert_close(gy,torch.full_like(gy,.5));torch.testing.assert_close(r,torch.zeros_like(r));torch.testing.assert_close(fs,f)
  torch.testing.assert_close(torch.exp(lxy[:,:,None]+lrz).sum((2,3,4)),torch.ones_like(mu),atol=1e-5,rtol=1e-5)
 def test_local_gate_variable_and_gradients_reachable(self):
  m=self.model();torch.nn.init.normal_(m.gate_x.weight);xy,xz,yz,h,b=self.inputs();opt=torch.optim.SGD(m.parameters(),.1)
  # spatial与末层残差均为零初始化，梯度按层逐步解锁。
  for _ in range(4):
   opt.zero_grad();mu,lxy,lrz=m(xy,xz,yz,h,b);loss=-lxy[...,0,0].sum()-lrz[...,0,0,0].sum()+mu.sum();loss.backward();opt.step()
  self.assertGreater(float(m.gate_x.weight.grad.abs().sum()),0);self.assertGreater(float(m.local1.weight.grad.abs().sum()),0);self.assertGreater(float(m.local2.weight.grad.abs().sum()),0)
  with torch.no_grad():
   g=torch.sigmoid(m.gate_x(m.xy(xy).float()));self.assertGreater(float(g.std()),0)

if __name__=='__main__':unittest.main()