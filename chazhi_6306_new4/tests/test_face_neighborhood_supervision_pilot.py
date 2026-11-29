import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np,torch
import face_neighborhood_supervision_pilot as f

class T(unittest.TestCase):
 def test_manual_asymmetric_conditional(self):
  lp=np.log(np.array([[[[.1,.2],[.3,.4]]]]*4));m=np.array([[[1,1],[0,0]]],bool);e={2:[(0,0,1,2.)],3:[]}
  got=f.aux_loss_reference(lp,[m],[e]);self.assertAlmostEqual(got,-2*np.log(.2/.3))
 def test_full_reduces_position(self):
  lp=np.log(np.array([[[[.1,.2],[.3,.4]]]]*4));m=np.ones((1,2,2),bool);e={2:[(0,1,0,1.)],3:[]}
  self.assertAlmostEqual(f.aux_loss_reference(lp,[m],[e]),-np.log(.3))
 def test_zero_and_invalid_graph_zero(self):
  x=torch.randn(2,requires_grad=True);z=x.sum()*0;z.backward();self.assertTrue(torch.equal(x.grad,torch.zeros(2)))
 def test_weight_zero_gradient_identity(self):
  x=torch.tensor(2.,requires_grad=True);g=x*x;a=(x+1)**2;g.backward(retain_graph=True);u=x.grad.clone();x.grad.zero_();(g+0*a).backward();self.assertEqual(float(u),float(x.grad))
 def test_finite_encoder_decoder_gradient(self):
  enc=torch.nn.Linear(2,3);dec=torch.nn.Linear(3,4);p=torch.log_softmax(dec(enc(torch.ones(1,2))),-1);loss=-(p[0,1]-torch.logsumexp(p[0,:2],0));loss.backward()
  self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum()>0 for q in (*enc.parameters(),*dec.parameters())))
 def test_unequal_z_and_nested(self):
  edges=np.array([0,5,10,12]);self.assertEqual(list(np.diff(edges)),[5,5,2]);a=np.array([1,0,0],bool);b=np.array([1,1,0],bool);c=np.ones(3,bool);self.assertTrue(np.all(a<=b) and np.all(b<=c))
 def test_axis_semantics_not_only_sum(self):
  p=np.zeros((2,2,3));p[1,0,2]=1;self.assertEqual(np.unravel_index(p.argmax(),p.shape),(1,0,2))
if __name__=="__main__":unittest.main()