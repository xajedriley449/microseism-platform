import unittest,numpy as np,torch
from src.conditional_height_correction import *

class HeightCorrectionTests(unittest.TestCase):
 def setUp(self):self.ze=np.arange(-10,16,5,dtype=float)
 def test_history_no_future(self):
  r=[[] for _ in range(12)];r[1]=[(2,1,0,0,3,'x')];a=history_features(r,self.ze);r[10]=[(3,2,0,0,9,'y')];b=history_features(r,self.ze);np.testing.assert_array_equal(a[:10],b[:10]);self.assertFalse(np.array_equal(a[11],b[11]))
 def test_regular_and_model_capacity(self):
  s=regular_static(self.ze);self.assertEqual(s.shape,(23,5));np.testing.assert_allclose(s.sum(0),2);a=HeightCorrector();b=HeightCorrector();self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()));self.assertEqual(a(torch.zeros(2,49,5)).abs().max(),0)
 def test_zero_delta_and_conservation(self):
  x=torch.randn(2,4,5,3,2);base=torch.log_softmax(x,2);q=corrected_log_r(base,torch.zeros(2,4,5));torch.testing.assert_close(q,base);torch.testing.assert_close(q.exp().sum(2),torch.ones(2,4,3,2))
 def test_geology_ratios(self):
  layers=[]
  e=np.linspace(15,-10,16)
  for i in range(15):layers.append({'top_z_m':e[i],'bottom_z_m':e[i+1],'lithology':f'R{i%8}'})
  s,n=geology_static(self.ze,layers);self.assertEqual((s.shape,len(n)),((23,5),8));np.testing.assert_allclose(s[:15].sum(0),1);np.testing.assert_allclose(s[15:].sum(0),1)
 def test_cd_exact(self):
  lxy=torch.log_softmax(torch.randn(1,4,2,2),-1).reshape(1,4,2,2);lr=torch.log_softmax(torch.randn(1,4,5,2,2),2);mu=torch.tensor([[1.,1.,2.,3.]]);ev=torch.tensor([[0,2,1,0,1,1]]);v=cd_conditional_nll(lxy,lr,mu,ev);num=2*lxy[0,2,0,1].exp()*lr[0,2,1,0,1].exp()+3*lxy[0,3,0,1].exp()*lr[0,3,1,0,1].exp();den=2*lxy[0,2,0,1].exp()+3*lxy[0,3,0,1].exp();torch.testing.assert_close(v,-torch.log(num/den))
 def test_gpu_volume_selection_and_compact_case(self):
  dev='cuda' if torch.cuda.is_available() else 'cpu';p=torch.tensor([[[.1,.4],[.2,.3]],[[.5,.05],[.15,.2]]],device=dev);vol=torch.tensor([[[1.,2.],[1.,1.]],[[2.,1.],[1.,1.]]],device=dev);q=gpu_volume_selections(p,vol,(.1,.5))
  for b in (.1,.5):self.assertEqual(q[b][0].shape,p.shape);self.assertGreaterEqual(q[b][1],b)
  z=compact_case_projections(p);self.assertEqual(z['xz'].shape,(2,2));self.assertEqual(z['yz'].shape,(2,2));self.assertNotIn('xyz',z)

if __name__=='__main__':unittest.main()