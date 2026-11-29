import os,unittest,numpy as np,torch
import run_fouryear_encoder3d_comparison as e
import run_fouryear_xyz_projection as xp
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
from spatial_review import mask_for

class Encoder3DTests(unittest.TestCase):
    def test_budget_cache_matches_reference(self):
        rng=np.random.default_rng(6306);area=rng.uniform(1,25,(9,13));area[rng.random(area.shape)<.2]=0;p=rng.random(area.shape);new=xp.area_selection(p,area)
        for b in xp.BUDGETS:
            old=mask_for(p,area,b);np.testing.assert_array_equal(new[b][0],old[0]);self.assertEqual(new[b][1],old[1])
        volume=rng.uniform(1,125,(7,9,13));volume[:,area==0]=0;q=rng.random(volume.shape);new=xp.volume_selection(q,volume)
        ids=np.flatnonzero(volume>0);order=ids[np.argsort(-(q.flat[ids]/volume.flat[ids]),kind="stable")];cum=np.cumsum(volume.flat[order]);total=volume.sum()
        for b in xp.BUDGETS:
            take=order[:np.searchsorted(cum,b*total,side="left")+1];m=np.zeros(volume.size,bool);m[take]=1;np.testing.assert_array_equal(new[b][0],m.reshape(volume.shape));self.assertEqual(new[b][1],float(volume.flat[take].sum()/total))
    @classmethod
    def setUpClass(c):
        # 设备锁定必须发生在CUDA缓存和张量构造之前；这是设备初始化，不启动训练。
        c.dev=e.ensure_training_gpu();c.d=build_data();c.xz,c.yz,c.ze,c.th,c.w,c.cuts,c.agg,_=build_projections(c.d);c.rec=e.xp.build_sparse_xyz(c.d,c.ze);c.cache=TrueProjectionCache(c.d,c.xz,c.yz,c.w,c.dev);c.b=e.SparseXYZBatcher(c.d,c.rec,c.ze,c.cache,c.dev)
    def test_device_identity_and_cuda_smoke(self):
        self.assertIn("RTX 4080 SUPER",torch.cuda.get_device_name(0));self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],e.LOCKED_UUID);m=e.make_encoder3d(self.d,self.ze,self.agg,self.dev,42);e.cuda_smoke(m,self.b,int(self.d.splits["train"][20]))
    def test_sparse_projection_and_gaussian_z_conservation(self):
        self.assertEqual(len(e.xp.verify_sparse(self.d,self.rec,self.xz,self.yz,self.ze)),13332);i=int(self.d.splits["validation"][0]);x,_,_,_=self.b.build([i]);j=i-1;gxy=torch.expm1(self.cache.xy[j,4:8].float());aux=torch.expm1(x[0,-1,4:8].float()).sum(1);torch.testing.assert_close(aux,gxy,rtol=2e-3,atol=2e-3)
    def test_causality(self):
        i=int(self.d.splits["validation"][10]);a=self.b.build([i])[0].clone();future=[list(x) for x in self.b.frames[i]];self.b.frames[i].append((0,0,0,0,999));b=self.b.build([i])[0];self.b.frames[i]=future;torch.testing.assert_close(a,b)
    def test_weighted_pool_axes(self):
        m=e.make_encoder3d(self.d,self.ze,self.agg,self.dev,42);h=torch.rand((1,4,len(self.ze)-1,len(self.d.y_edges)-1,len(self.d.x_edges)-1),device=self.dev)*m.valid3[None,None];xy,xz,yz=m.pooled(h);torch.testing.assert_close(xy,(h*m.wz[None,None,:,None,None]).sum(2));torch.testing.assert_close(xz,(h*m.wy[None,None,None]).sum(3));torch.testing.assert_close(yz,(h*m.wx[None,None,None]).sum(4))
    def test_output_loss_batch_and_reload(self):
        m=e.make_encoder3d(self.d,self.ze,self.agg,self.dev,43);ids=list(map(int,self.d.splits["validation"][:2]));x,y,h,r=self.b.build(ids)
        with torch.inference_mode(),torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,h,r);_,p=e.xp.dense_prob(mu,lxy,lrz)
        self.assertTrue(torch.isfinite(mu).all() and torch.all(mu>=0));torch.testing.assert_close(p.sum((2,3,4)),torch.ones_like(mu,dtype=torch.float64));self.assertTrue(torch.all(p[:,:,:,self.d.areas<=0]==0));parts=e.direct_loss(mu,lxy,lrz,y,e.xp.batch_events(self.rec,ids,self.dev));self.assertTrue(all(torch.isfinite(q).all() for q in parts))
        q=e.make_encoder3d(self.d,self.ze,self.agg,self.dev,99);q.load_state_dict(m.state_dict())
        with torch.inference_mode(),torch.cuda.amp.autocast(True):u=m(x[:1],h[:1],r[:1]);v=q(x[:1],h[:1],r[:1])
        for a,b in zip(u,v):torch.testing.assert_close(a,b)

if __name__=="__main__":unittest.main()