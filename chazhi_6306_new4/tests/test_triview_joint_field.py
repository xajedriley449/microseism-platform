import unittest
import numpy as np
import torch
from src.triview_joint_field import *


class TestTriViewJointField(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3);self.geo=GridGeometry(np.array([0,2,5.]),np.array([0,3,7.]),np.array([0,4,5.]));self.xyz=torch.tensor(normalized_coordinates(self.geo));self.g=torch.rand(16,2);self.g/=self.g.sum(0);self.lv=torch.tensor(np.log(self.geo.volume),dtype=torch.float32);self.f=(torch.randn(1,16,2,2,requires_grad=True),torch.randn(1,16,2,2,requires_grad=True),torch.randn(1,16,2,2,requires_grad=True))
    def test_shape_normalization_marginals(self):
        m=JointFieldDecoder('T');lp=m.log_mass(self.f,self.g,self.xyz,self.lv,1,False);self.assertEqual(tuple(lp.shape),(1,2,2,2));torch.testing.assert_close(lp.exp().sum(),torch.tensor(1.));torch.testing.assert_close(lp.exp().sum(1).sum(),torch.tensor(1.))
    def test_chunk_dense_forward_gradient(self):
        a=JointFieldDecoder('T');b=JointFieldDecoder('T');b.load_state_dict(a.state_dict());e=torch.tensor([[0,1,1,1,1.]])
        x=event_loss_terms(a.log_mass(self.f,self.g,self.xyz,self.lv,1,False),e,self.geo)[0];x.backward();ga=a.mlp[0].weight.grad.clone();f=tuple(q.detach().clone().requires_grad_() for q in self.f);y=event_loss_terms(b.log_mass(f,self.g,self.xyz,self.lv,2,False),e,self.geo)[0];y.backward();torch.testing.assert_close(x,y);torch.testing.assert_close(ga,b.mlp[0].weight.grad,rtol=2e-5,atol=2e-6)
    def test_disabled_view_has_no_dependency(self):
        m=JointFieldDecoder('Sxy');a=m.log_mass((self.f[0],None,None),self.g,self.xyz,self.lv,1,False);b=m.log_mass((self.f[0],torch.randn_like(self.f[1]),torch.randn_like(self.f[2])),self.g,self.xyz,self.lv,1,False);torch.testing.assert_close(a,b)
    def test_all_active_gradients(self):
        m=JointFieldDecoder('T');e=torch.tensor([[0,1,1,1,1.]]);loss=event_loss_terms(m.log_mass(self.f,self.g,self.xyz,self.lv,1,False),e,self.geo)[0];loss.backward();self.assertTrue(all(q.grad is not None and q.grad.abs().sum()>0 for q in self.f))
    def test_xyz_only(self):
        m=JointFieldDecoder('Txyz');e=torch.tensor([[0,0,0,0,2.]]);loss,s=event_loss_terms(m.log_mass(self.f,self.g,self.xyz,self.lv,1,False),e,self.geo,True);self.assertTrue(torch.isfinite(loss));self.assertNotIn('xy',s)
    def test_initialization_and_parameters(self):
        q=shared_initial_decoders(42);states=[list(m.state_dict().values()) for m in q.values()];self.assertTrue(all(all(torch.equal(x,y) for x,y in zip(states[0],s)) for s in states[1:]));self.assertEqual(q['T'].nominal_parameters(),q['Sxy'].nominal_parameters());self.assertLess(q['Sxy'].active_parameters(),q['T'].active_parameters())
    def test_last_cell_and_exact_distance(self):
        self.assertAlmostEqual(self.geo.dz[-1],1.);mask=np.zeros(self.geo.shape,bool);mask[0,0,0]=1;self.assertAlmostEqual(exact_point_to_boxes((4,6,5),mask,self.geo),np.sqrt(2**2+3**2+1**2))
    def test_budget_density_and_tie(self):
        p=np.array([.1,.4,.2,.3]);m=np.array([1.,4.,1.,4.]);a,x=density_budget_mask(p,m,.2);self.assertTrue(a[2]);self.assertTrue(a[0]);self.assertEqual(x['selected_measure'],2.)


if __name__=='__main__': unittest.main()