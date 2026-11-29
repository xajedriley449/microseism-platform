import sys,unittest,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from xyz_joint_height_residual import *
class Tests(unittest.TestCase):
 def test_zero_and_normalization(self):
  torch.manual_seed(1);m=XYZJointHeightResidual();h=torch.randn(3,7,12);b=torch.randn(3,2,7);q=corrected_level_logq(m,h,b);self.assertTrue(torch.allclose(q,b.log_softmax(2),atol=1e-6));self.assertTrue(torch.allclose(q.exp().sum(2),torch.ones(3,2)))
 def test_gradient_and_joint_nonseparable(self):
  torch.manual_seed(2);m=XYZJointHeightResidual();m.fc2.weight.data.normal_();h=torch.randn(4,5,12,requires_grad=True);r=m(h);r.sum().backward();self.assertGreater(h.grad.abs().sum(),0);self.assertFalse(torch.allclose(r[0,:,0],r[1,:,0]))
 def test_local_mix(self):
  q=torch.log(torch.tensor([[[.8,.2],[.1,.9]]]));w=torch.tensor([[.75,.25]]);self.assertAlmostEqual(float(cd_logprob(q,w,torch.tensor([0])).exp()),.625,6)
if __name__=='__main__':unittest.main()