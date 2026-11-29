import sys,unittest,torch,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from xy_plan_conditioned import *
class T(unittest.TestCase):
 def test_mass_axis_and_no_z(self):
  m=PlanXY();x=torch.randn(2,9,4,7,11);c=torch.randn(2,20,7,11);p=m(x,c,torch.zeros(7,11)).exp();self.assertTrue(torch.allclose(p.sum((1,2)),torch.ones(2),atol=1e-5));self.assertEqual(p.shape,(2,7,11))
 def test_count_loss_event_equivalence(self):
  lp=torch.log_softmax(torch.randn(1,3,4).flatten(1),1).reshape(1,3,4);t=torch.zeros_like(lp);t[0,1,2]=2;t[0,2,1]=1;l,n=count_nll(lp,t);self.assertAlmostEqual(l.item(),float(-(2*lp[0,1,2]+lp[0,2,1])/3),places=6)
 def test_real_update(self):
  m=PlanXY();opt=torch.optim.Adam(m.parameters(),1e-3);x=torch.randn(1,9,4,7,11);c=torch.randn(1,20,7,11);t=torch.zeros(1,7,11);t[0,2,3]=1
  before={k:v.clone() for k,v in m.state_dict().items()}
  for _ in range(3):opt.zero_grad();l,_=count_nll(m(x,c,torch.zeros(7,11)),t);l.backward();opt.step()
  self.assertTrue(all(any(torch.any(m.state_dict()[k]!=before[k]) for k in m.state_dict() if k.startswith(prefix)) for prefix in ('stem','gates','candidate','dec1','out')))
if __name__=='__main__':unittest.main()