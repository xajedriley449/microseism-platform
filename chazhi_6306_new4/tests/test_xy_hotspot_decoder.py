import unittest,torch,numpy as np
from src.xy_hotspot_decoder import *
class T(unittest.TestCase):
 def setUp(self):self.x=np.arange(11)*5.;self.y=np.arange(7)*5.;self.a=torch.zeros(7,11);self.xi=torch.randn(2,9,2,7,11);self.c=torch.randn(2,20,7,11)
 def test_mass_axis_boundary_width(self):
  for m in (GridXY(),HotspotXY(self.x,self.y)):
   p=m(self.xi,self.c,self.a).exp();self.assertEqual(p.shape,(2,7,11));self.assertTrue(torch.allclose(p.sum((1,2)),torch.ones(2),atol=2e-5));self.assertTrue(torch.isfinite(p).all())
 def test_common_initial_identical(self):
  torch.manual_seed(42);c=CommonEncoder();g=GridXY();g.common.load_state_dict(c.state_dict());h=HotspotXY(self.x,self.y);h.common.load_state_dict(c.state_dict());self.assertTrue(all(torch.equal(g.common.state_dict()[k],h.common.state_dict()[k]) for k in c.state_dict()))
 def test_hotspot_all_paths_gradient(self):
  m=HotspotXY(self.x,self.y);t=torch.zeros(2,7,11);t[0,1,2]=1;t[1,5,8]=1;l,_=count_nll(m(self.xi,self.c,self.a),t);l.backward();q=m.head.bias.grad[1:].reshape(8,6);self.assertTrue(torch.isfinite(q).all());self.assertTrue(torch.all(q.abs().sum(0)>0))
 def test_count_weight(self):
  lp=torch.log_softmax(torch.randn(1,7,11).flatten(1),1).reshape(1,7,11);t=torch.zeros_like(lp);t[0,1,2]=2;t[0,3,4]=1;l,n=count_nll(lp,t);self.assertAlmostEqual(l.item(),float(-(2*lp[0,1,2]+lp[0,3,4])/3),places=5)
 def test_micro_accumulation_matches_full(self):
  torch.manual_seed(3);m1=GridXY();m2=GridXY();m2.load_state_dict(m1.state_dict());t=torch.zeros(2,7,11);t[0,1,2]=2;t[1,4,8]=1;den=t.sum()
  (-(t*m1(self.xi,self.c,self.a)).sum()/den).backward()
  for i in range(2):(-(t[i:i+1]*m2(self.xi[i:i+1],self.c[i:i+1],self.a)).sum()/den).backward()
  self.assertLess(max(float((a.grad-b.grad).abs().max()) for a,b in zip(m1.parameters(),m2.parameters())),2e-5)
if __name__=='__main__':unittest.main()