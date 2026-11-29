import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from xy_distance_aux_supervision import margin_numerator,total_loss
class T(unittest.TestCase):
 def test_conservation_and_gradient(self):
  z=torch.tensor([[[1.,0.],[0.,0.]]],requires_grad=True);lp=z.flatten(1).log_softmax(1).reshape_as(z);c=torch.tensor([[[1.,0.],[0.,1.]]]);b=torch.tensor([[[0,1],[2,4]]]);x,d,t,n,a=total_loss(lp,c,b,[True]);self.assertEqual(float(n),2);self.assertEqual(float(a),2);t.backward();self.assertTrue(torch.isfinite(z.grad).all())
 def test_target_mass_lowers_loss(self):
  c=torch.tensor([[[1.,0.],[0.,0.]]]);b=torch.tensor([[[0,1],[2,4]]]);a=torch.tensor([[[2.,0.],[0.,0.]]]).flatten(1).log_softmax(1).reshape(1,2,2);q=torch.zeros(1,2,2).flatten(1).log_softmax(1).reshape(1,2,2);self.assertLess(float(margin_numerator(a,c,b,[True])[0]),float(margin_numerator(q,c,b,[True])[0]))
 def test_invalid_zero(self):
  lp=torch.zeros(1,2,2).flatten(1).log_softmax(1).reshape(1,2,2);c=torch.ones(1,2,2);b=torch.zeros(1,2,2,dtype=torch.long);n,e=margin_numerator(lp,c,b,[False]);self.assertEqual(float(n),0);self.assertEqual(float(e),0)
if __name__=='__main__':unittest.main()