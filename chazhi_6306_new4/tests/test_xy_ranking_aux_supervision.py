import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from xy_ranking_aux_supervision import *
class T(unittest.TestCase):
 def test_stable_tie_and_exclude_positive(self):
  s=torch.zeros(6);c=torch.tensor([0,1,0,0,0,0]);self.assertEqual(stable_hard_negative_indices(s,c,3).tolist(),[0,2,3])
 def test_count_weight_and_shift(self):
  s=torch.tensor([[0.,1.,2.,3.]],requires_grad=True);c=torch.tensor([[2.,0.,1.,0.]]);a=rank_numerator(s,c,k=2)[0];b=rank_numerator(s+9,c,k=2)[0];self.assertTrue(torch.allclose(a,b));a.backward();self.assertLess(float(s.grad[0,0]),0);self.assertGreater(float(s.grad[0,3]),0)
 def test_direction_and_coefficient(self):
  c=torch.tensor([[1.,0.,0.]]);a=torch.tensor([[0.,1.,2.]]);b=torch.tensor([[2.,1.,0.]]);self.assertLess(float(rank_numerator(b,c,2)[0]),float(rank_numerator(a,c,2)[0]));x,r,t,d,_,_=total_loss(a.log_softmax(1),c);self.assertTrue(torch.allclose(t,x+.1*r))
 def test_empty_finite(self):
  for c in (torch.zeros(1,3),torch.ones(1,3)):
   self.assertTrue(torch.isfinite(rank_numerator(torch.zeros(1,3),c)[0]))
if __name__=='__main__':unittest.main()