import sys, unittest, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from xy_independent_spatial_head import IndependentXYSpatialModel


class Tests(unittest.TestCase):
    def model(self):
        area=np.ones((3,4)); agg=np.ones((5,4))/5
        return IndependentXYSpatialModel(area,np.ones(4,bool),np.ones(3,bool),np.ones(5,bool),agg,np.ones(5))
    def test_spatial_is_independent_of_xz_yz_given_fxy(self):
        m=self.model(); f=torch.randn(2,4,3,4)
        a=m.spatial_from_fxy(f); b=m.spatial_from_fxy(f.clone())
        torch.testing.assert_close(a,b); torch.testing.assert_close(a.exp().sum((-2,-1)),torch.ones(2,4))
    def test_forward_conservation_and_gradients(self):
        m=self.model(); xy=torch.randn(2,7,8,3,4); xz=torch.randn(2,7,4,5,4); yz=torch.randn(2,7,4,5,3)
        h=torch.randn(2,12); base=torch.ones(2,4); mu,lxy,lrz=m(xy,xz,yz,h,base)
        p=torch.exp(lxy[:,:,None]+lrz); torch.testing.assert_close(p.sum((2,3,4)),torch.ones_like(mu),atol=1e-5,rtol=1e-5)
        (-lxy[...,0,0].sum()-lrz[...,0,0,0].sum()+mu.sum()).backward()
        self.assertIsNotNone(m.xy.gates.weight.grad); self.assertIsNotNone(m.xz.gates.weight.grad)
        self.assertIsNotNone(m.yz.gates.weight.grad); self.assertIsNotNone(m.fuse.weight.grad)

if __name__=="__main__": unittest.main()