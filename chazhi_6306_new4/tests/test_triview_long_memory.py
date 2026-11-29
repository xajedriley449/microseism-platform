import unittest
import numpy as np
import torch
from src.triview_long_memory import *

class TestLongMemory(unittest.TestCase):
 def test_boundaries_future_and_availability(self):
  x=np.arange(1,71,dtype=np.int32)[:,None,None];f,m,s,r=memory_features(x,((1,4),(5,9)),np.arange(10,40));self.assertAlmostEqual(r[10,0,0,0],np.log1p((7+8+9+10)/4));self.assertAlmostEqual(r[3,0,0,0],np.log1p((1+2+3)/3));self.assertEqual(r[3,2,0,0],.75);y=x.copy();y[20:]=999;g=memory_features(y,((1,4),(5,9)),np.arange(10,20))[3];np.testing.assert_equal(r[:20],g[:20])
 def test_long_windows_disjoint(self):
  x=np.ones((70,1,1),np.int32);r=memory_features(x,WINDOWS['TL'],np.arange(60,70))[3];self.assertAlmostEqual(r[60,0,0,0],np.log(2));self.assertAlmostEqual(r[60,1,0,0],np.log(2));self.assertAlmostEqual(r[20,2,0,0],11/21);self.assertEqual(r[20,3,0,0],0)
 def test_branch_zero_and_second_step_gradient(self):
  torch.manual_seed(1);b=MemoryBranch();x=torch.randn(2,4,5,6);self.assertEqual(float(b(x).abs().sum()),0);o=torch.optim.SGD(b.parameters(),.1);b(x).sum().backward();o.step();o.zero_grad();b(x).square().sum().backward();self.assertGreater(float(b.net[0].weight.grad.abs().sum()),0)
 def test_equal_capacity_initialization(self):
  q=shared_memory_branches(42);self.assertEqual(sum(p.numel() for p in q['TR'].parameters()),sum(p.numel() for p in q['TL'].parameters()));self.assertTrue(all(torch.equal(a,b) for a,b in zip(q['TR'].state_dict().values(),q['TL'].state_dict().values())))
 def test_projection_conservation(self):
  c=np.zeros((2,4,2,3),np.int16);c[0,0,1,2]=1;e=[[(0,1,2,'1',0,0,2.,0,'x')],[]];q=projected_ab_counts(c,e,np.array([0,5,10]),3,2);self.assertEqual(q['xy'][0].sum(),q['xz'][0].sum());self.assertEqual(q['xy'][0].sum(),q['yz'][0].sum())
if __name__=='__main__':unittest.main()