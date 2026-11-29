import unittest, numpy as np, torch
from src.joint_count_field import JointCountField,joint_daily_loss,full_voxel_poisson
from src.triview_joint_field import GridGeometry,normalized_coordinates

class TestJointCountField(unittest.TestCase):
 def tiny(self,arm):
  torch.manual_seed(7);m=JointCountField(arm);sh=((2,3),(2,3),(2,2));b={n:(torch.randn(1,9,2,*s),torch.randn(1,20,*s)) for n,s in zip(('xy','xz','yz'),sh)}
  g=GridGeometry(np.arange(4),np.arange(3),np.arange(3));gz=torch.rand(16,2);gz/=gz.sum(0);xyz=torch.tensor(normalized_coordinates(g));lv=torch.tensor(np.log(g.volume),dtype=torch.float32);meas=(torch.ones(2,3),torch.ones(2,3),torch.ones(2,2));hm=torch.randn(1,38)
  return m,b,hm,meas,(gz,xyz,lv)
 def test_mass_count_projection_conservation(self):
  m,b,h,w,s=self.tiny('JOINT');mu,lp,_=m(b,h,w,s,1,False);p=lp.exp();torch.testing.assert_close(p.sum(),torch.tensor(1.));torch.testing.assert_close((mu[:,None,None,None]*p).sum(),mu.sum())
  torch.testing.assert_close(p.sum(1).sum(),torch.tensor(1.));torch.testing.assert_close(p.sum(2).sum(),torch.tensor(1.));torch.testing.assert_close(p.sum(3).sum(),torch.tensor(1.))
 def test_joint_poisson_identity_and_multievent(self):
  mu=torch.tensor([2.],requires_grad=True);p=torch.tensor([.25,.75]).log().reshape(1,1,1,2);e=torch.tensor([[0,0,0,1,2.]])
  got=full_voxel_poisson(mu,p,e);want=(2-2*torch.log(mu)-2*torch.log(torch.tensor(.75))+torch.lgamma(torch.tensor(3.))).sum();torch.testing.assert_close(got,want)
 def test_zero_day(self):
  mu=torch.tensor([.7],requires_grad=True);lp=torch.zeros(1,1,1,1,requires_grad=True);loss,q=joint_daily_loss(mu,lp,torch.empty(0,5));torch.testing.assert_close(loss,mu.sum());loss.backward();self.assertIsNone(lp.grad);torch.testing.assert_close(mu.grad,torch.ones(1))
 def test_mining_mask_invariance(self):
  m,b,h,w,s=self.tiny('JOINT_NO_MINING');a=m(b,h,w,s,1,False)[0:2]
  for k in b:b[k]=(b[k][0],b[k][1]+99)
  h[:,18:]+=99;c=m(b,h,w,s,1,False)[0:2];torch.testing.assert_close(a[0],c[0]);torch.testing.assert_close(a[1],c[1])

 def test_count_only_gradient_contract(self):
  for arm,expected in [('SEP',False),('JOINT',True),('JOINT_NO_MINING',True)]:
   m,b,h,w,s=self.tiny(arm);mu=m(b,h,w,s,1,False,False)[0];mu.sum().backward()
   got=sum(float(p.grad.abs().sum()) for p in m.views.parameters() if p.grad is not None)
   self.assertEqual(got>0,expected)

if __name__=='__main__':unittest.main()