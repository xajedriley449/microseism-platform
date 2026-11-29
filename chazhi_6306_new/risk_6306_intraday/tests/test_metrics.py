import unittest
import numpy as np
from .._compat.metrics import *
class MetricTests(unittest.TestCase):
 def setUp(self):
  self.a=np.array([[1.,2.],[0.,1.]]);self.m=physical_weights(self.a,[0,2,5],[0,6,12,18,24]);self.r=normalized(self.m[2])*.2;self.n=np.zeros_like(self.r);self.n[1,0,0,0]=2
 def test_exact_physical_budget(self):
  for b,s in budget_weights(self.r,self.m[2]).items():self.assertAlmostEqual(float((s*self.m[2]).sum()),b*self.m[2].sum())
 def test_uniform_density_ties(self):
  for b,s in budget_weights(self.m[2],self.m[2]).items():np.testing.assert_allclose(s[self.m[2]>0],b)
 def test_inactive_cells_never_selected(self):
  for s in budget_weights(self.r,self.m[2]).values():self.assertFalse(s[self.m[2]==0].any())
 def test_density_not_mass(self):
  s=budget_weights(np.array([10.,2.]),np.array([100.,1.]),[1/101])[1/101];np.testing.assert_array_equal(s,[0,1])
 def test_budget_one(self):
  s=budget_weights(self.r,self.m[2],[1])[1];np.testing.assert_array_equal(s[self.m[2]>0],1)
 def test_duplicate_event_weighting(self):
  d,e=evaluate_day(self.r,self.n,self.m);self.assertEqual(d['events'],2);self.assertEqual(e[0]['events'],2);self.assertAlmostEqual(d['joint_nll_sum'],2*e[0]['joint_nll'])
 def test_nll_chain(self):
  d,_=evaluate_day(self.r,self.n,self.m);self.assertAlmostEqual(d['joint_nll_sum'],d['xyz_nll_sum']+d['time_given_xyz_nll_sum'])
 def test_poisson_zero_days(self):
  d,e=evaluate_day(self.r,self.n*0,self.m);self.assertAlmostEqual(d['poisson_nll'],.2);self.assertEqual(e,[])
 def test_poisson_factorial(self):
  d,_=evaluate_day(self.r,self.n,self.m);self.assertAlmostEqual(d['poisson_nll'],.2-2*np.log(self.r[1,0,0,0])+np.log(2))
 def test_top_ties(self):self.assertEqual(top_hit([.25]*4,[0,0,0,1]),.25)
 def test_no_positive_ap(self):self.assertTrue(np.isnan(ap([0,0],[1,2])))
 def test_ap_ties(self):self.assertAlmostEqual(ap([0,1],[.3,.3]),.5)
 def test_zero_field_rejected(self):
  with self.assertRaises(ValueError):evaluate_day(self.r*0,self.n,self.m)
 def test_bad_axes_rejected(self):
  with self.assertRaises(ValueError):evaluate_day(self.r,self.n[:2],self.m)
 def test_negative_field_rejected(self):
  with self.assertRaises(ValueError):evaluate_day(-self.r,self.n,self.m)
 def test_reference_preserves_marginals(self):
  r=np.random.default_rng(3).uniform(.01,1,self.r.shape)*(self.m[2]>0);prior=fit_priors(self.n,self.m[2],10);vs=dict(reference_fields(r,prior,self.n))
  for k in ('fixed_time','uniform_time','independent_time'):np.testing.assert_allclose(vs[k].sum(0),r.sum(0))
  np.testing.assert_allclose(vs['independent_time'].sum((1,2,3)),r.sum((1,2,3)));np.testing.assert_allclose(vs['fixed_z'].sum(1),r.sum(1))
 def test_joint_association_detectable(self):
  r=np.array([[.45,.05],[.05,.45]])[:,:,None,None];n=np.zeros_like(r);n[0,0]=1;m=physical_weights([[1]],[0,1,2],[0,12,24]);prior=fit_priors(n,m[2],10)
  ind=dict(reference_fields(r,prior,n))['independent_time'];d,_=evaluate_day(r,n,m);di,_=evaluate_day(ind,n,m)
  self.assertLess(d['joint_nll_sum'],di['joint_nll_sum']);self.assertAlmostEqual(d['time_nll_sum'],di['time_nll_sum']);self.assertAlmostEqual(d['xyz_nll_sum'],di['xyz_nll_sum'])
 def test_prior_finite_and_normalized(self):
  p=fit_priors(self.n*0,self.m[2],10);self.assertAlmostEqual(p['q'].sum(),1);self.assertTrue((p['q'][self.m[2]>0]>0).all())
 def test_interval_zero_events(self):
  x=paired_block_interval(['2023-01-01','2023-01-15'],[0,0],[0,0],repeats=10);self.assertIsNone(x['lower']);self.assertEqual(x['zero_event_resamples'],10)
 def test_paired_identical(self):
  x=paired_block_interval(['2023-01-01','2023-01-15'],[0,0],[1,1],repeats=50);self.assertEqual(x['delta'],0);self.assertEqual(x['lower'],0)
