import unittest,numpy as np
from src.bandwidth_existing40_small_budget import expected_hits_numpy,validate_uniform

class TestBudget(unittest.TestCase):
 def test_nonuniform_volume_and_partial_tie(self):
  d=np.array([4.,3.,3.,1.]);v=np.array([2.,1.,3.,5.]);h=expected_hits_numpy(d,v,[0,1,2,3],[1.,3.,4.,11.])
  np.testing.assert_allclose(h[:,0],[.5,0,0,0]);np.testing.assert_allclose(h[:,1],[1,.25,.25,0]);np.testing.assert_allclose(h[:,2],[1,.5,.5,0]);np.testing.assert_allclose(h[:,-1],1)
 def test_monotone(self):
  h=expected_hits_numpy(np.array([3.,2.,1.]),np.array([2.,5.,7.]),[0,1,2],[1,3,8,14]);self.assertTrue(np.all(np.diff(h,axis=1)>=0))
 def test_uniform_expectation(self):
  a,b=validate_uniform();self.assertAlmostEqual(a,.1);self.assertAlmostEqual(b,.5)
 def test_cd_mix(self):
  pc=np.array([.8,.2]);pd=np.array([.1,.9]);mu=np.array([3.,1.]);np.testing.assert_allclose((mu[0]*pc+mu[1]*pd)/mu.sum(),[.625,.375])
if __name__=="__main__":unittest.main()