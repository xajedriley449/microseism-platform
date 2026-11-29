import sys,unittest
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from domain_data import build_data
from run_fouryear_xyz_projection import build_sparse_xyz
from kde_borehole170 import load_layers
from mining_conditioned_kde import *

class MiningConditionedKDETests(unittest.TestCase):
 @classmethod
 def setUpClass(c):
  c.d=build_data();c.rec=build_sparse_xyz(c.d,c.d.z_edges);c.t=target_features(c.d.days,c.d.splits['train']);c.t['days']=c.d.days;c.k=ConditionedKDE(c.d,c.rec,load_layers(),c.d.splits['train'],c.t)
 def test_source_and_target_states(self):
  self.assertEqual(self.d.metadata['selected_events'],13332);self.assertGreater(self.t['valid'][self.d.splits['train']].sum(),0);self.assertGreater(np.ptp(self.t['advance'][self.d.splits['train']][self.t['valid'][self.d.splits['train']]]),0);self.assertTrue(np.any(self.t['valid']& (self.t['advance']==0)));self.assertTrue(np.any(~self.t['valid']))
 def test_weight_degeneracy_and_missing(self):
  i=int(self.d.splits['validation'][10]);a=condition_weights(self.t,self.d.splits['train'],i,np.inf,np.inf)[0];self.assertTrue(np.array_equal(a,np.ones_like(a)));j=int(np.flatnonzero(~self.t['valid'])[0]);w,_,_,fb=condition_weights(self.t,self.d.splits['train'],j,90,.5);wt=condition_weights(self.t,self.d.splits['train'],j,90,np.inf)[0];np.testing.assert_allclose(w,wt);self.assertEqual(fb,'target_advance_missing')
 def test_prior_mass_and_probability(self):
  i=int(self.d.splits['validation'][20]);mu=2.3
  for H in HS:
   for h in HCONDS:
    q=self.k.components(i,2,H,h,mu);self.assertAlmostEqual(q['layer'].sum(),mu,10);self.assertTrue(np.all(q['layer']>=0))
 def test_m0_dense_and_fast(self):
  i=int(np.where(self.d.days=='2023-04-18')[0][0]);p=self.k.dense(i,np.inf,np.inf)
  for e in self.d.events[i][:10]:
   g,z,y,x=e[:4];a,b,_,_=self.k.event_prob(i,g,z,y,x,np.inf,np.inf);self.assertAlmostEqual(a,p[g,z,y,x],12);self.assertAlmostEqual(b,p[g,:,y,x].sum(),12)
 def test_aggregated_recent_convolution_matches_per_event_reference(self):
  i=int(np.where(self.d.days=='2023-04-18')[0][0]);aggregated=np.zeros(self.k.shape)
  for j in range(i-9,i):
   for g,z,y,x,n,_ in self.rec[j]:aggregated[g,z,y,x]+=n
  aggregated=gaussian_filter1d(gaussian_filter(aggregated,sigma=(0,0,16,16),mode='constant',cval=0.,truncate=4.),2,axis=1,mode='constant',cval=0.,truncate=4.)
  reference=np.zeros(self.k.shape)
  for j in range(i-9,i):
   for g,z,y,x,n,_ in self.rec[j]:
    v=np.zeros(self.k.shape[1:]);v[z,y,x]=n;reference[g]+=gaussian_filter1d(gaussian_filter(v,sigma=(0,16,16),mode='constant',cval=0.,truncate=4.),2,axis=0,mode='constant',cval=0.,truncate=4.)
  np.testing.assert_allclose(aggregated,reference,rtol=1e-13,atol=1e-14)
 def test_cd_and_nll_decomposition(self):
  i=int(np.where(self.d.days=='2023-06-09')[0][0]);mu=np.array([1,2,3,4.])
  for e in [x for x in self.d.events[i] if x[0] in (2,3)]:
   g,z,y,x=e[:4];p,px,_,_=self.k.event_prob(i,g,z,y,x,365,1);self.assertAlmostEqual(-np.log(p),-np.log(px)-np.log(p/px),12)
 def test_count_gradient(self):
  rng=np.random.default_rng(1);X=rng.normal(size=(20,5));y=rng.poisson(1.2,size=20);o=rng.normal(size=20);w=rng.normal(size=6)*.1;f,g=poisson_objective(w,X,y,o);eps=1e-6;fd=np.array([(poisson_objective(w+np.eye(6)[j]*eps,X,y,o)[0]-poisson_objective(w-np.eye(6)[j]*eps,X,y,o)[0])/(2*eps) for j in range(6)]);np.testing.assert_allclose(g,fd,rtol=1e-5,atol=1e-7)
  self.assertEqual(count_design(self.d,self.t,[20],False,2).shape,(1,16))
 def test_future_event_causality(self):
  i=int(self.d.splits['validation'][50]);a=self.k.event_prob(i,2,10,10,10,np.inf,1)[0];old=self.rec[i+1];self.rec[i+1]=old+[(2,10,10,10,999,'future')];b=self.k.event_prob(i,2,10,10,10,np.inf,1)[0];self.rec[i+1]=old;self.assertEqual(a,b)
 def test_selection_uses_validation_rows_only(self):
  rows=[{"H_days":H,"h":h,"xyz_nll_per_event":10+(0 if H==365 and h==1 else 1)} for H in HS for h in HCONDS];s=select_candidates(rows);self.assertEqual((s['MTC']['H_days'],s['MTC']['h']),(365.,1.));self.assertTrue(np.isinf(s['M0']['H_days']))

if __name__=='__main__':unittest.main()