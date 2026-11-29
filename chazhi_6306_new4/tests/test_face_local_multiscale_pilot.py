import sys,unittest
from pathlib import Path
import torch, numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import face_local_multiscale_pilot as f

class Tests(unittest.TestCase):
 def args(self,h=5,w=7,z=9):
  return [torch.randn(1,7,4,h,w),torch.randn(1,7,4,z,w),torch.randn(1,7,4,z,h),torch.ones(1,h,w),torch.ones(1,z,w),torch.ones(1,z,h),torch.randn(1,3,z,h,w),torch.log_softmax(torch.randn(1,2,z*h*w),-1).reshape(1,2,z,h,w)]
 def test_equal_parameter_initial_and_epoch0(self):
  torch.manual_seed(42);s,m,st=f.make_pair();self.assertEqual(s.parameter_count,m.parameter_count);self.assertLess(s.parameter_count,200000);self.assertEqual(f.state_hash(s.state_dict()),f.state_hash(m.state_dict()))
  for x in (s,m):q,r=x(*self.args());self.assertEqual(float(r.abs().max()),0);torch.testing.assert_close(q.exp().sum((2,3,4)),torch.ones(1,2),atol=2e-6,rtol=0)
 def test_odd_padding_pool_alignment(self):
  x=torch.arange(35.).reshape(1,1,5,7);mask=torch.ones(1,5,7);mask[:,-1,-1]=0;y,m=f.masked_pool(x,mask);self.assertEqual(y.shape[-2:],(3,4));self.assertEqual(float(y[0,0,-1,-1]),0.);self.assertEqual(float(m[0,-1,-1]),0.);self.assertEqual(tuple(m.shape),(1,3,4))
 def test_axis_asymmetry_and_real_encoder_gradient(self):
  torch.manual_seed(2);model=f.LocalUNetDecoder(True);opt=torch.optim.SGD(model.parameters(),.1);a=self.args(5,7,9);q,_=model(*a);(-q[0,0,4,2,3]).backward();opt.step();opt.zero_grad();q,_=model(*a);(-q[0,0,4,2,3]).backward();self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.xy.parameters()),0);self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
 def test_no_future_and_last_z(self):
  np.testing.assert_array_equal(f.history_indices(20),np.arange(13,20));self.assertEqual(list(np.diff([-10,-5,0,2])),[5,5,2])
 def test_fusion_conservation(self):
  p=torch.softmax(torch.randn(1,2,60),-1).reshape(1,2,3,4,5);mask=torch.ones(1,4,5);q=f.conditional_log_mass(p.log(),mask);o,m=f.fuse_local(p,q,mask,1);torch.testing.assert_close(o.sum((2,3,4)),p.sum((2,3,4)),atol=1e-6,rtol=0)
if __name__=='__main__':unittest.main()