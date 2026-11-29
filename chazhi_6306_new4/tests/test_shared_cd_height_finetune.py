import sys,unittest,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from shared_cd_height_finetune import *
class Tests(unittest.TestCase):
 def test_epoch0_thickness_and_gather(self):
  m=SharedCDDecoder();fxy=torch.randn(2,4,3,5);fxz=torch.randn(2,4,7,5);fyz=torch.randn(2,4,7,3);dz=torch.arange(1,8.).log();q=event_logq(m,fxy,fxz,fyz,torch.tensor([0,1]),torch.tensor([1,2]),torch.tensor([3,4]),dz);self.assertTrue(torch.allclose(q.exp(),dz.exp()[None]/dz.exp().sum(),atol=1e-6))
 def test_gradient_reaches_all_inputs(self):
  torch.manual_seed(2);m=SharedCDDecoder();m.fc2.weight.data.normal_();x=[torch.randn(1,4,*s,requires_grad=True) for s in ((3,5),(7,5),(7,3))];q=event_logq(m,*x,torch.tensor([0]),torch.tensor([1]),torch.tensor([2]),torch.zeros(7));(-q[0,3]).backward();self.assertTrue(all(v.grad.abs().sum()>0 for v in x))
 def test_full_axis(self):
  m=SharedCDDecoder();a=torch.randn(4,3,5);b=torch.randn(4,7,5);c=torch.randn(4,7,3);q=full_height_logq(m,a,b,c,torch.zeros(7),1);self.assertEqual(q.shape,(7,5));self.assertTrue(torch.allclose(q.exp().sum(0),torch.ones(5)))
if __name__=='__main__':unittest.main()