import unittest,numpy as np
from domain_data import build_data
from run_fouryear_xyz_projection import build_sparse_xyz
from fouryear_data import prior_recent_rate
from kde_borehole170 import load_layers
from kde_prior_attribution import PriorKDE,METHODS

class PriorAttributionTests(unittest.TestCase):
 @classmethod
 def setUpClass(c):
  c.d=build_data();c.r=build_sparse_xyz(c.d,c.d.z_edges);c.k=PriorKDE(c.d,c.r,load_layers(),c.d.splits['train']);c.mu=prior_recent_rate(c.d.counts,c.d.splits['train'])[0]
 def test_fast_dense_layers_all_methods(self):
  for day in ('2023-04-18','2023-06-09','2023-06-12'):
   i=int(np.where(self.d.days==day)[0][0])
   for name in METHODS:
    p=self.k.dense(i,name)
    for g in range(4):np.testing.assert_allclose(self.k.components(i,g,name,self.mu[i,g])['layer'],self.k.direct_layers(p[g],self.mu[i,g]),rtol=2e-5,atol=2e-7*max(1.,self.mu[i,g]))
 def test_alpha_zero_and_uniform_fallback(self):
  i=next(int(i) for i in self.d.splits['validation'] if not self.k.history(i,3));q=self.k.components(i,3,'prior0_z10',self.mu[i,3]);self.assertTrue(q['fallback']);self.assertEqual(q['train'].sum(),0);np.testing.assert_allclose(self.k.dense(i,'prior0_z10')[3],self.k.vp,atol=1e-15)
 def test_mu_future_and_cd_conservation(self):
  i=int(self.d.splits['validation'][20]);before=self.k.dense(i,'prior1_z10').copy();self.r[i+1].append((0,0,0,0,999,'future'));np.testing.assert_array_equal(before,self.k.dense(i,'prior1_z10'));self.r[i+1].pop()
  for name in METHODS:
   q=sum((self.k.components(i,g,name,self.mu[i,g])['layer'] for g in (2,3)),np.zeros(15));self.assertAlmostEqual(q.sum(),self.mu[i,2:4].sum(),places=10)
 def test_event_probability_dense(self):
  i=int(np.where(self.d.days=='2023-06-09')[0][0]);p=self.k.dense(i,'prior1_z10')
  for g,z,y,x,n,s in self.r[i]:
   a,b,f=self.k.event_prob(i,g,z,y,x,'prior1_z10');self.assertTrue(np.isclose(a,p[g,z,y,x],rtol=2e-5,atol=1e-12));self.assertTrue(np.isclose(b,p[g,:,y,x].sum(),rtol=2e-5,atol=1e-12))
if __name__=='__main__':unittest.main()