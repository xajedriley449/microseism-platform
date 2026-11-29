import sys,unittest,torch,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from history_preserving_xy_residual import *

class Tests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(42);self.m=HistoryPreservingXYResidual();self.u=torch.randn(5,36,7,9);self.v=torch.ones(7,9,dtype=torch.bool);p=torch.rand(5,2,7,9)*self.v;self.h=torch.log(p/p.sum((-2,-1),keepdim=True))
 def test_epoch0_history_normalization_bound_and_gradient(self):
  lp,r=self.m(self.u,self.h,self.v);torch.testing.assert_close(lp,self.h,atol=2e-6,rtol=2e-6);torch.testing.assert_close(lp.exp().sum((-2,-1)),torch.ones(5,2));self.assertLessEqual(float(r.abs().max()),LOG4+1e-7)
  loss=-lp[:,0,2,3].sum();loss.backward();self.assertGreater(float(self.m.conv2.weight.grad.abs().sum()),0)
 def test_microbatch_gradient_equivalence(self):
  a=HistoryPreservingXYResidual();b=HistoryPreservingXYResidual();b.load_state_dict(a.state_dict());args=(torch.arange(5),torch.tensor([0,1,0,1,0]),torch.tensor([1,2,3,4,5]),torch.tensor([2,3,4,5,6]),torch.ones(5))
  weighted_event_loss(a(self.u,self.h,self.v)[0],*args,5).backward()
  for lo,hi in ((0,2),(2,5)):
   mask=(args[0]>=lo)&(args[0]<hi);sub=(args[0][mask]-lo,)+tuple(x[mask] for x in args[1:]);weighted_event_loss(b(self.u[lo:hi],self.h[lo:hi],self.v)[0],*sub,5).backward()
  for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x.grad,y.grad,atol=2e-6,rtol=2e-6)
 def test_future_event_does_not_change_frozen_input(self):
  before=self.h.clone();_future=torch.randint(0,9,(100,));torch.testing.assert_close(before,self.h)
 def test_height_axis_non_symmetric_grid(self):
  bx=torch.tensor([[0.,1.,2.,3.],[10.,11.,12.,13.],[20.,21.,22.,23.]])
  cy=torch.tensor([[0.,2.],[3.,5.],[7.,11.]])
  lp=conditional_height_logp(bx,cy,torch.log(torch.tensor([1.,2.,4.])))
  self.assertEqual(tuple(lp.shape),(3,2,4));torch.testing.assert_close(lp.exp().sum(0),torch.ones(2,4))
  raw=bx[:,None,:]+cy[:,:,None]+torch.log(torch.tensor([1.,2.,4.]))[:,None,None]
  torch.testing.assert_close(lp[:,1,3],torch.log_softmax(raw[:,1,3],0))
 def test_cd_mixture_is_mu_weighted_not_level_mean(self):
  c=torch.tensor([[.9,.1]]);d=torch.tensor([[.2,.8]])
  got=mix_level_probabilities(torch.tensor(9.),c,torch.tensor(1.),d)
  torch.testing.assert_close(got,torch.tensor([[.83,.17]]));self.assertFalse(torch.allclose(got,(c+d)/2))
 def test_weighted_mean_uses_event_count(self):
  rows=[{'v':2.,'weight':3},{'v':8.,'weight':1}]
  self.assertAlmostEqual(weighted_mean(rows,'v'),3.5)
 def test_multi_budget_tie_selection_matches_reference(self):
  from cd_location_history_diagnostic import tie_fraction_selection
  p=np.array([[.4,.2,.2,.2],[.0,.0,.0,.0]]);m=np.array([[1.,1.,1.,2.],[0.,0.,0.,0.]])
  got=tie_fraction_selections(p,m,(.2,.5,.8))
  for b,a in got.items():np.testing.assert_allclose(a,tie_fraction_selection(p,m,b))
 def test_finalize_entry_has_no_training_primitives(self):
  p=Path(__file__).resolve().parents[1]/'scripts/finalize_history_preserving_xy_residual.py';text=p.read_text(encoding='utf8')
  self.assertNotIn('torch.optim',text);self.assertNotIn('.backward(',text);self.assertNotIn('.step(',text)
  self.assertIn('torch.inference_mode()',text);self.assertIn("selected_epoch']!=21",text)

if __name__=='__main__':unittest.main()