import sys,unittest,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cd_xy_direct_ranker import *
class Tests(unittest.TestCase):
 def test_model(self):
  torch.manual_seed(42);m=Ranker();self.assertEqual(sum(p.numel() for p in m.parameters()),369);q=m(torch.randn(7,21),torch.ones(7));self.assertAlmostEqual(float(q.exp().sum()),1,6)
 def test_windows_no_future(self):
  c=np.zeros((12,4,2,2),np.float32);c[10,0,0,0]=99;a=activity6(c,10);self.assertEqual(float(a.max()),0)
 def test_smooth_and_distance(self):
  a=np.zeros((9,9));a[4,4]=3;b=smooth_count(a,1);self.assertAlmostEqual(b.sum(),3,5);self.assertEqual(rectangle_distance(1,1,np.array([[1]],bool),np.array([0,2]),np.array([0,2])),0)
 def test_real_update(self):
  torch.manual_seed(42);m=Ranker();o=torch.optim.Adam(m.parameters(),1e-3);x=torch.randn(20,21);q=m(x,torch.ones(20));(-q[3]).backward();o.step();self.assertGreater(float(m.net[2].weight.abs().max()),0)
if __name__=='__main__':unittest.main()