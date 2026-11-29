import sys,unittest,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cd_height_global_z_context import ZMixer
class Tests(unittest.TestCase):
 def test_parameter_count_and_identity(self):
  m=ZMixer();self.assertEqual(sum(p.numel() for p in m.parameters()),2491);x=torch.randn(2,4,75,7);self.assertTrue(torch.equal(m(x),x))
 def test_nonlocal_z_path_not_softmax(self):
  m=ZMixer();m.w2.weight.data.fill_(.01);x=torch.zeros(1,4,75,2);a=m(x);x[:,:,40,0]=1;b=m(x);self.assertNotEqual(float(a[:,:,2,0].sum()),float(b[:,:,2,0].sum()));self.assertEqual(float(a[:,:,2,1].sum()),float(b[:,:,2,1].sum()))
 def test_real_parameters_receive_gradient_and_update(self):
  m=ZMixer();m.w2.weight.data.normal_();x=torch.randn(2,4,75,3);p0={k:v.clone() for k,v in m.state_dict().items()};o=torch.optim.SGD(m.parameters(),.01);m(x).square().mean().backward();self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in m.parameters()));o.step();self.assertTrue(any(not torch.equal(v,p0[k]) for k,v in m.state_dict().items()))
if __name__=='__main__':unittest.main()