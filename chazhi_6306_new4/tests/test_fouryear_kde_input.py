import unittest,numpy as np,torch
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_input import gaussian_count,xy_features,Cache,make_model

class KdeInputTests(unittest.TestCase):
 @classmethod
 def setUpClass(c):c.d=build_data();c.xz,c.yz,c.ze,c.th,c.w,c.cuts,c.agg,c.rows=build_projections(c.d)
 def test_counts_contract(self):
  self.assertEqual(int(self.d.counts.sum()),12778);self.assertEqual(self.d.counts.sum((0,2,3)).tolist(),[6229,5873,624,52]);self.assertEqual([int(self.d.counts[x].sum()) for x in self.d.splits.values()],[3294,1405,8079])
 def test_zero_and_conservation(self):
  z=np.zeros((4,107,304));self.assertTrue(np.array_equal(gaussian_count(z,self.d.areas),z));x=z.copy();x[0,50,150]=7;s=gaussian_count(x,self.d.areas);np.testing.assert_allclose(s.sum((1,2)),x.sum((1,2)),atol=1e-9);self.assertTrue(np.all(s[:,self.d.areas<=0]==0))
 def test_nonperiodic_edge(self):
  a=np.ones((9,9))*25;x=np.zeros((4,9,9));x[0,0,0]=1;s=gaussian_count(x,a,1);self.assertGreater(s[0,0,0],s[0,-1,-1]);self.assertAlmostEqual(s.sum(),1)
 def test_frame_causality_and_duplicate(self):
  a=xy_features(self.d,False);np.testing.assert_array_equal(a[:,:4],a[:,4:]);i=int(self.d.splits['validation'][10]);old=self.d.counts.copy();self.d.counts[i:]+=3;b=xy_features(self.d,True);self.d.counts[:]=old;c=xy_features(self.d,True);np.testing.assert_array_equal(b[i-7:i],c[i-7:i])
 def test_same_capacity_initialization(self):
  torch.manual_seed(42);a=make_model(self.d,self.ze,self.agg,torch.device('cpu'));torch.manual_seed(42);b=make_model(self.d,self.ze,self.agg,torch.device('cpu'));self.assertEqual(sum(x.numel() for x in a.parameters()),5052);self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values())))
 def test_cache_equal_non_xy_and_output(self):
  dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');a=Cache(self.d,self.xz,self.yz,self.w,False,dev);b=Cache(self.d,self.xz,self.yz,self.w,True,dev);self.assertTrue(torch.equal(a.xz,b.xz) and torch.equal(a.yz,b.yz) and torch.equal(a.hist,b.hist) and torch.equal(a.target,b.target));m=make_model(self.d,self.ze,self.agg,dev);q=next(a.batches([int(self.d.splits['validation'][0])],1));
  with torch.cuda.amp.autocast(enabled=dev.type=='cuda'):mu,lp=m(q[0],q[1],q[2],q[4],q[5])
  p=lp.double().exp();self.assertTrue(torch.isfinite(mu).all() and torch.isfinite(p).all());np.testing.assert_allclose(p.sum((-2,-1)).detach().cpu(),1,atol=1e-10);self.assertTrue(torch.all(p.masked_select(torch.as_tensor(self.d.areas<=0,device=dev)[None,None])==0));np.testing.assert_allclose((mu.double()*p.sum((-2,-1))).detach().cpu(),mu.detach().cpu(),rtol=1e-6)

if __name__=='__main__':unittest.main()