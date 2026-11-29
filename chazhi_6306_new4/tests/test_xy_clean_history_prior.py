import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from unittest import mock
import numpy as np,torch
from xy_clean_history_prior import *
from xy_clean_legacy_protocol import XYModel

class TestHistoryPrior(unittest.TestCase):
 def test_prior_history_only_and_target_invariant(self):
  c=np.zeros((12,4,7,8),np.int16);c[1,2,3,4]=1;a=np.full((7,8),25.)
  p=history_prior(c,a);c[10,3,1,1]=99;q=history_prior(c,a)
  self.assertTrue(np.array_equal(p[10],q[10]));self.assertFalse(np.array_equal(p[11],q[11]));self.assertTrue(np.all(p>0));self.assertLess(abs(float(p.sum(1).sum(1)[10])-1),1e-6)
 def test_empty_fallback(self):
  p=history_prior(np.zeros((10,4,3,4),np.int16),np.full((3,4),25.));self.assertTrue(np.allclose(p,1/12))
 def test_zero_head_equals_prior_and_bound(self):
  d=XYModel(False);torch.nn.init.zeros_(d.head.weight);torch.nn.init.zeros_(d.head.bias);m=from_direct_state(d.state_dict());x=torch.randn(2,9,2,6,7);h=torch.rand(2,6,7);h/=h.sum((1,2),keepdim=True);lp=m(x,h.log())
  self.assertTrue(torch.allclose(lp.exp(),h,atol=2e-7));r=m.correction(x);self.assertLessEqual(float(r.abs().max()),A+1e-6);self.assertTrue(direct_parameter_match(d,m))
 def test_nh_has_no_mining_interface(self):
  m=HistoryPriorModel(False);self.assertFalse(m.mining);self.assertEqual(m.fusion.in_channels,8)
 def test_stable_normalization(self):
  s=torch.tensor([[[1e6,-1e6]]]);h=torch.tensor([[[.3,.7]]]);p=limited_log_probability(s,h.log()).exp();self.assertTrue(torch.isfinite(p).all());self.assertAlmostEqual(float(p.sum()),1,6)
if __name__=='__main__':unittest.main()