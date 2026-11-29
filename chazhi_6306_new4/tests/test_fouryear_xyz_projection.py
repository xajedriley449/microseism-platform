import unittest,numpy as np,torch
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
from run_fouryear_xyz_projection import (build_sparse_xyz,verify_sparse,make_model,sequences,batch_events,loss_components,dense_prob,volume_selection,objective,NAMES)

class XYZProjectionTests(unittest.TestCase):
 @classmethod
 def setUpClass(c):
  c.d=build_data();c.xz,c.yz,c.ze,c.th,c.w,c.cuts,c.agg,_=build_projections(c.d);c.rec=build_sparse_xyz(c.d,c.ze)
 def test_sparse_three_projection_conservation(self):
  rows=verify_sparse(self.d,self.rec,self.xz,self.yz,self.ze);self.assertEqual(len(rows),13332);self.assertEqual(set(rows),set(self.d.source_rows))
 def test_volume_edges(self):
  v=np.diff(self.ze)[:,None,None]*self.d.areas[None];self.assertAlmostEqual(np.diff(self.ze)[-1],.93,places=6);self.assertTrue(np.all(v[:,self.d.areas<=0]==0));self.assertAlmostEqual(v.sum(),self.d.areas.sum(dtype=np.float64)*(self.ze[-1]-self.ze[0]),places=1)
 def test_model_contract_initial_height_and_loss(self):
  dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");c=TrueProjectionCache(self.d,self.xz,self.yz,self.w,dev);m=make_model(self.d,self.ze,self.agg,dev);self.assertEqual(sum(x.numel() for x in m.parameters()),5092);i=int(self.d.splits["validation"][0]);x,a,z,y,h,r=sequences(c,[i]);
  with torch.cuda.amp.autocast(enabled=dev.type=="cuda"):mu,lxy,lrz=m(x,a,z,h,r)
  _,p=dense_prob(mu,lxy,lrz);np.testing.assert_allclose(p.sum((2,3,4)).cpu().detach(),1,atol=1e-10);np.testing.assert_allclose(p.sum(2).cpu().detach(),lxy.exp().double().cpu().detach(),atol=1e-8);expected=np.diff(self.ze)/np.diff(self.ze).sum();np.testing.assert_allclose(lrz.exp()[0,0,:,0,0].cpu().detach(),expected,rtol=1e-6);parts=loss_components(mu,lxy,lrz,y,batch_events(self.rec,[i],dev));self.assertTrue(all(torch.isfinite(v).all() for v in parts.values()))
 def test_axis_decomposition_and_volume_budget(self):
  p=np.arange(2*3*4,dtype=float).reshape(2,3,4)+1;p/=p.sum();xy=p.sum(0);rz=p/xy[None];z,y,x=1,2,3;self.assertAlmostEqual(-np.log(p[z,y,x]),-np.log(xy[y,x])-np.log(rz[z,y,x]));vol=np.ones_like(p);sel=volume_selection(p,vol);self.assertTrue(sel[.2][0][np.unravel_index(np.argmax(p),p.shape)])
 def test_projection_objective_gradients_are_finite(self):
  dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");c=TrueProjectionCache(self.d,self.xz,self.yz,self.w,dev);m=make_model(self.d,self.ze,self.agg,dev);ids=np.asarray([int(self.d.splits["train"][20])]);x,a,z,y,h,r=sequences(c,ids)
  with torch.cuda.amp.autocast(enabled=dev.type=="cuda"):mu,lxy,lrz=m(x,a,z,h,r);parts=loss_components(mu,lxy,lrz,y,batch_events(self.rec,ids,dev));loss=objective(parts,NAMES[1]).sum()
  loss.backward();grads=[p.grad for p in m.parameters() if p.grad is not None];self.assertTrue(all(torch.isfinite(g).all() for g in grads));self.assertGreater(sum(float(g.abs().sum()) for g in grads),0.)

if __name__=="__main__":unittest.main()