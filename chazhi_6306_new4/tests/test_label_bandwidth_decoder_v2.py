import sys,unittest,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from label_bandwidth_decoder_v2 import LabelBandwidthDecoderV2
from run_fouryear_xyz_projection import StructuredXYZModel

def model(c="direct",s="on"):
 area=np.ones((3,4),np.float32);agg=np.full((2,4),.5);return LabelBandwidthDecoderV2(area,np.ones(4,bool),np.ones(3,bool),np.ones(2,bool),agg,np.ones(2),np.arange(4),np.arange(3),np.array([0.,2.]),[1,2,3,4],c,s)
def inputs(base=1,mining=None):
 torch.manual_seed(3);return (torch.randn(2,7,8,3,4),torch.randn(2,7,4,2,4),torch.randn(2,7,4,2,3),torch.randn(2,12),torch.full((2,4),float(base)),torch.zeros(2,10) if mining is None else mining)
class TestDecoder(unittest.TestCase):
 def test_legacy_off_equivalent(self):
  agg=np.full((2,4),.5);n=model("legacy","off");o=StructuredXYZModel(np.ones((3,4),np.float32),np.ones(4,bool),np.ones(3,bool),np.ones(2,bool),agg,np.ones(2));n.load_legacy_state(o.state_dict());a=inputs();x=n(*a);y=o(*a[:5]);[torch.testing.assert_close(i,j) for i,j in zip(x,y)]
 def test_direct_not_bound_to_base_and_switches_independent(self):
  n=model("direct","off");a=inputs(1);u=n(*a);b=list(a);b[4]=a[4]*19;v=n(*b);torch.testing.assert_close(u[0],v[0]);n.spatial_context="on";w=n(*a);torch.testing.assert_close(u[0],w[0]);n.count_mode="legacy";z=n(*a);torch.testing.assert_close(w[1],z[1]);torch.testing.assert_close(w[2],z[2])
 def test_context_changes_p_and_grad(self):
  n=model();a=inputs();m=torch.ones(2,10);m[:,5:]=1;b=list(a);b[5]=m;u=n(*a);v=n(*b);self.assertGreater(float((u[1]-v[1]).abs().max()),0);(-v[1].mean()-v[2].mean()).backward();self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in n.context.parameters()))
 def test_missing_values_neutral_and_mass(self):
  n=model();m=torch.zeros(2,10);a=inputs(mining=m);b=list(a);q=m.clone();q[:,:5]=999;b[5]=q;u=n(*a);v=n(*b);torch.testing.assert_close(u[1],v[1]);torch.testing.assert_close(u[2],v[2]);self.assertTrue(torch.isfinite(u[0]).all() and (u[0]>=0).all());torch.testing.assert_close(u[1].exp().sum((-2,-1)),torch.ones(2,4));torch.testing.assert_close(u[2].exp().sum(2),torch.ones_like(u[2].sum(2)))
if __name__=="__main__":unittest.main()