import unittest,numpy as np
from fouryear_data import build_data,prior_recent_rate
from run_kde_spatial_baseline import kde_probabilities,mask_for

class KDETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d=build_data();cls.mean=cls.d.counts[cls.d.splits['train']].mean(0,dtype=np.float64)
    def test_probability_and_edge(self):
        p=kde_probabilities(self.d,int(self.d.splits['validation'][0]),4,self.mean);self.assertTrue(np.all(p>=0));np.testing.assert_allclose(p.sum((1,2)),1,atol=1e-12);self.assertTrue(np.isfinite(p).all());self.assertTrue(np.all(p[:,self.d.areas<=0]==0))
    def test_causal_target_and_future_invariant(self):
        i=int(self.d.splits['validation'][20]);p=kde_probabilities(self.d,i,4,self.mean);c=self.d.counts.copy();c[i:]+=123
        class X:pass
        x=X();x.counts=c;x.splits=self.d.splits;x.areas=self.d.areas
        np.testing.assert_array_equal(p,kde_probabilities(x,i,4,self.mean))
    def test_mu_identity_and_partial_area(self):
        mu,_=prior_recent_rate(self.d.counts,self.d.splits['train']);self.assertTrue(np.all(mu>0));self.assertTrue(np.any((self.d.areas>0)&(self.d.areas<25)));p=kde_probabilities(self.d,int(self.d.splits['evaluation'][0]),2,self.mean);m,a=mask_for(p[0],self.d.areas,.1);self.assertTrue(m.any());self.assertGreaterEqual(a,.1)

if __name__=="__main__":unittest.main()