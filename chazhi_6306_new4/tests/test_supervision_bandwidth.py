import unittest,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from supervision_bandwidth import axis_mass,dense_q,soft_parts,mixed_objective,precompute_axes
class Tests(unittest.TestCase):
 def setUp(self):self.e=(np.array([0.,5.,10.]),np.array([0.,5.,10.]),np.array([-10.,-5.,-1.,0.]));self.ev=(2,0,0,0,1,"7",.1,9.9,-.1,1.,"x")
 def test_axis_mass_edges_short_z(self):
  for c in (.01,5,9.99):q=axis_mass(self.e[0],c,2.5);self.assertTrue(np.isfinite(q).all());self.assertGreaterEqual(q.min(),0);self.assertAlmostEqual(q.sum(),1)
 def test_zero_and_duplicates(self):
  self.assertEqual(dense_q([],self.e,5,2.5).sum(),0)
  for n in (1,3,5):self.assertAlmostEqual(dense_q([self.ev]*n,self.e,5,2.5).sum(),n)
 def test_soft_dense_loss_and_gradient(self):
  q=dense_q([self.ev],self.e,5,2.5);a=torch.randn(1,4,2,2,requires_grad=True);r=torch.randn(1,4,3,2,2,requires_grad=True);lxy=torch.log_softmax(a.flatten(2),2).reshape_as(a);lrz=torch.log_softmax(r,2);s=soft_parts(lxy,lrz,[[self.ev]],self.e,5,2.5,precompute_axes([[self.ev]],self.e,5,2.5));ref=-(torch.as_tensor(q[None],dtype=torch.float32)*(lxy[:,:,None]+lrz)).sum((2,3,4));torch.testing.assert_close(s,ref);gs=torch.autograd.grad(s.sum(),(a,r),retain_graph=True);gr=torch.autograd.grad(ref.sum(),(a,r));torch.testing.assert_close(gs[0],gr[0]);torch.testing.assert_close(gs[1],gr[1])
 def test_rho_identities(self):
  p={"count":torch.tensor([[2.]]),"xyz":torch.tensor([[3.]])};self.assertEqual(mixed_objective(p,torch.tensor([[9.]]),0).item(),5);self.assertEqual(mixed_objective(p,p["xyz"],.7).item(),5)
if __name__=="__main__":unittest.main()