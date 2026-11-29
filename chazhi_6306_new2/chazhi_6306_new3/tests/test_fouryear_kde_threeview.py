import copy,unittest,numpy as np,torch
from fouryear_data import build_data
from run_fouryear_energy import seed_all
from run_fouryear_threeview import build_projections,rolling_views
from run_fouryear_kde_input import Cache as ArtificialCache,xy_features,make_model
from run_fouryear_kde_threeview import TrueProjectionCache

class KdeThreeViewTests(unittest.TestCase):
 @classmethod
 def setUpClass(c):
  c.d=build_data();c.xz,c.yz,c.ze,c.th,c.w,c.cuts,c.agg,c.rows=build_projections(c.d)
 def test_projection_conservation_and_xy_contract(self):
  t=self.d.counts.sum((2,3),dtype=np.int64);np.testing.assert_array_equal(self.xz.sum((2,3),dtype=np.int64),t);np.testing.assert_array_equal(self.yz.sum((2,3),dtype=np.int64),t);self.assertEqual(len(self.rows),12778)
 def test_cache_exact_xy_target_history_base_and_true_z(self):
  dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");old=ArtificialCache(self.d,self.xz,self.yz,self.w,True,dev);new=TrueProjectionCache(self.d,self.xz,self.yz,self.w,dev)
  for k in ("xy","target","hist","base"):self.assertTrue(torch.equal(getattr(old,k),getattr(new,k)),k)
  _,a,b=rolling_views(self.d,self.xz,self.yz,self.w,False);self.assertTrue(torch.equal(new.xz,torch.from_numpy(a).to(device=dev,dtype=new.xz.dtype)));self.assertTrue(torch.equal(new.yz,torch.from_numpy(b).to(device=dev,dtype=new.yz.dtype)));self.assertFalse(torch.equal(old.xz,new.xz))
 def test_small_z_change_only_changes_true_auxiliary(self):
  # 人工移动同一入选事件的Z格：XY与人工边际投影不变，实际投影按预期改变且总数守恒。
  day,g=np.argwhere(self.xz.sum((2,3))>0)[0];iz,ix=np.argwhere(self.xz[day,g]>0)[0];iz2=(int(iz)+1)%self.xz.shape[2];xz2=self.xz.copy();xz2[day,g,iz,ix]-=1;xz2[day,g,iz2,ix]+=1
  a=rolling_views(self.d,self.xz,self.yz,self.w,True);b=rolling_views(self.d,xz2,self.yz,self.w,True);t=rolling_views(self.d,self.xz,self.yz,self.w,False);u=rolling_views(self.d,xz2,self.yz,self.w,False)
  np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);self.assertFalse(np.array_equal(t[1],u[1]));np.testing.assert_array_equal(xz2.sum((2,3)),self.xz.sum((2,3)))
 def test_target_and_future_do_not_affect_input(self):
  i=int(self.d.splits["validation"][20]);base=xy_features(self.d,True);counts=self.d.counts.copy();self.d.counts[i:]+=7;changed=xy_features(self.d,True);self.d.counts[:]=counts;np.testing.assert_array_equal(base[i-7:i],changed[i-7:i])
  xz=self.xz.copy();yz=self.yz.copy();xz[i:]+=3;yz[i:]+=3;a=rolling_views(self.d,self.xz,self.yz,self.w,False);b=rolling_views(self.d,xz,yz,self.w,False);np.testing.assert_array_equal(a[1][i-7:i],b[1][i-7:i]);np.testing.assert_array_equal(a[2][i-7:i],b[2][i-7:i])
 def test_structure_initialization_and_output_contract(self):
  dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");seed_all(42);a=make_model(self.d,self.ze,self.agg,dev);seed_all(42);b=make_model(self.d,self.ze,self.agg,dev);self.assertEqual(sum(x.numel() for x in a.parameters()),5052);self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values())))
  c=TrueProjectionCache(self.d,self.xz,self.yz,self.w,dev);q=next(c.batches([int(self.d.splits["validation"][0])],1));
  with torch.no_grad(),torch.cuda.amp.autocast(enabled=dev.type=="cuda"):mu,lp=a(q[0],q[1],q[2],q[4],q[5])
  p=lp.double().exp();self.assertTrue(torch.isfinite(mu).all() and torch.isfinite(p).all());np.testing.assert_allclose(p.sum((-2,-1)).cpu(),1,atol=1e-10);self.assertTrue(torch.all(p.masked_select(torch.as_tensor(self.d.areas<=0,device=dev)[None,None])==0));np.testing.assert_allclose((mu.double()*p.sum((-2,-1))).cpu(),mu.cpu(),rtol=1e-6)

if __name__=="__main__":unittest.main()