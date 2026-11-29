import unittest,numpy as np,torch
from fouryear_data import build_data
from run_fouryear_threeview import build_projections,z_geometry,rolling_views,make_model,Cache

class ThreeViewTests(unittest.TestCase):
 @classmethod
 def setUpClass(c):c.d=build_data();c.xz,c.yz,c.ze,c.th,c.w,c.cuts,c.agg,c.rows=build_projections(c.d)
 def test_projection_conservation_and_xy_contract(self):
  t=self.d.counts.sum((2,3));np.testing.assert_array_equal(self.xz.sum((2,3)),t);np.testing.assert_array_equal(self.yz.sum((2,3)),t);self.assertEqual(int(t.sum()),12778);self.assertEqual(len(self.rows),12778)
 def test_z_edges_bins_and_alignment(self):
  self.assertEqual(self.ze.shape,(76,));self.assertAlmostEqual(self.th[-1],.93,places=6);np.testing.assert_allclose(self.agg.sum(0),1);self.assertEqual(self.agg.shape,(75,4))
 def test_control_ignores_z_and_true_uses_z(self):
  a=rolling_views(self.d,self.xz,self.yz,self.w,True);xz2=self.xz.copy();xz2[0,0,0,0]+=1;b=rolling_views(self.d,xz2,self.yz,self.w,True);np.testing.assert_array_equal(a[1],b[1]);t=rolling_views(self.d,self.xz,self.yz,self.w,False);u=rolling_views(self.d,xz2,self.yz,self.w,False);self.assertFalse(np.array_equal(t[1],u[1]))
 def test_future_invariance(self):
  i=int(self.d.splits['validation'][20]);a=rolling_views(self.d,self.xz,self.yz,self.w,False);c=self.d.counts.copy();c[i:]+=7
  class D:pass
  d=D();d.counts=c;b=rolling_views(d,self.xz,self.yz,self.w,False);np.testing.assert_array_equal(a[0][i-7:i],b[0][i-7:i])
 def test_same_parameters_and_initialization(self):
  torch.manual_seed(42);a=make_model(self.d,self.ze,self.agg,torch.device('cpu'));torch.manual_seed(42);b=make_model(self.d,self.ze,self.agg,torch.device('cpu'));self.assertEqual(sum(x.numel() for x in a.parameters()),sum(x.numel() for x in b.parameters()));self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values())))
 def test_forward_probability_and_lambda(self):
  dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');c=Cache(self.d,self.xz,self.yz,self.w,False,dev);m=make_model(self.d,self.ze,self.agg,dev);batch=next(c.batches([int(self.d.splits['validation'][0])],1));
  with torch.cuda.amp.autocast(enabled=dev.type=='cuda'):mu,lp=m(batch[0],batch[1],batch[2],batch[4],batch[5])
  p=lp.double().exp();self.assertEqual(tuple(p.shape),(1,4,107,304));np.testing.assert_allclose(p.sum((-2,-1)).detach().cpu(),1,atol=1e-10);self.assertTrue(torch.all(p.masked_select(torch.as_tensor(self.d.areas<=0,device=dev)[None,None])==0));np.testing.assert_allclose((mu.double()*p.sum((-2,-1))).detach().cpu(),mu.detach().cpu(),rtol=1e-6)

if __name__=='__main__':unittest.main()