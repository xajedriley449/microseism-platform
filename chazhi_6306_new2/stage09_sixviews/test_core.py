import os, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from stage09_sixviews.utils import setup_source,VIEWS,RunLock,save_pt,load_pt
setup_source(Path(os.environ.get('STAGE09_SOURCE_ROOT',HERE.parent)))
from stage09_sixviews.network import SixViewModel,loss_per_sample,consistency_per_sample,fixed_time_views
from stage09_sixviews.dataset import six_targets
from stage09_sixviews.evaluation import coverage,ap,complete_or_counterfactual
from stage09_sixviews.runtime import EagerStep,optimizer_for,graph_check
from stage09_sixviews.training import train_one
torch.set_num_threads(2)

def fixture(device='cpu'):
    cfg={'learning_rate':.0003,'weight_decay':.0001,'gradient_clip':5.,'effective_batch':4,
         'temporal_weight':1.,'day_weight':.1,'consistency_weight':.1,'time_bins':4}
    gen=torch.Generator().manual_seed(90);means=np.array([2.,1.,.2,.1],np.float32);shape=(4,6,8)
    raw=torch.randint(0,3,(6,4,4,*shape),generator=gen).float()
    y={'XY':raw.sum((2,3)),'XZ':raw.sum((2,4)),'YZ':raw.sum((2,5)),
       'TX':raw.sum((3,4)),'TY':raw.sum((3,5)),'TZ':raw.sum((4,5))}
    inp={'grid':torch.rand(6,7,8,*shape,generator=gen),
         'global':torch.rand(6,7,8,generator=gen),'flags':torch.zeros(6,7,3)}
    class TinyCache:
        def __init__(self):
            self.ctx=SimpleNamespace(cfg=cfg,shape=shape,h=4,means=means,indices={'train':np.arange(6)})
            self.device=torch.device(device);self.means=torch.tensor(means,device=device)
        def batch(self,ids,pad_to=None):
            n=len(ids);size=pad_to or n;idx=np.pad(ids,(0,size-n),mode='edge')
            b={k:v[idx].to(device) for k,v in inp.items()};target={k:v[idx].to(device) for k,v in y.items()}
            mask=torch.zeros(size,device=device);mask[:n]=1
            return b,target,mask
    return TinyCache()

class CoreTests(unittest.TestCase):
    def test_clock_boundaries_and_conservation(self):
        stamps=pd.to_datetime(['2023-09-10 00:00:00','2023-09-10 05:59:59','2023-09-10 06:00:00',
                              '2023-09-10 12:00:00','2023-09-10 18:00:00','2023-09-10 23:59:59']).tz_localize('Asia/Shanghai')
        g=pd.DataFrame({'timestamp':stamps,'band':[3]*6,'ix_new':[1]*6,'iy_new':[2]*6,'iz_new':[0]*6})
        out=six_targets(g,(3,4,5))
        self.assertEqual(out['TX'][3,:,1].tolist(),[2,1,1,2])
        for a in out.values():self.assertEqual(a.sum(),6)
        self.assertEqual(out['XY'][3,2,1],6)

    def test_label_projections_match_independent_4d(self):
        g=pd.DataFrame({'timestamp':pd.date_range('2021-01-01',periods=24,freq='h',tz='Asia/Shanghai'),
          'band':np.arange(24)%4,'ix_new':np.arange(24)%5,'iy_new':np.arange(24)%4,'iz_new':np.arange(24)%3})
        a=np.zeros((4,4,3,4,5),np.float32)
        for r in g.itertuples():a[r.band,r.timestamp.hour//6,r.iz_new,r.iy_new,r.ix_new]+=1
        expected=[a.sum((1,2)),a.sum((1,3)),a.sum((1,4)),a.sum((2,3)),a.sum((2,4)),a.sum((3,4))]
        actual=six_targets(g,(3,4,5))
        for k,v in zip(VIEWS,expected):np.testing.assert_array_equal(actual[k],v)

    def test_vectorized_A_encoder_output_and_gradient(self):
        cache=fixture();b,_,_=cache.batch(np.arange(3));a=SixViewModel((4,6,8),4,cache.ctx.means,'P6')
        z=a.encode(b,False);z.square().sum().backward();grad={n:p.grad.clone() for n,p in a.named_parameters() if p.grad is not None}
        a.zero_grad(set_to_none=True);v=a.encode(b,True);v.square().sum().backward()
        torch.testing.assert_close(z,v,rtol=2e-5,atol=1e-6)
        for n,p in a.named_parameters():
            if n in grad:torch.testing.assert_close(grad[n],p.grad,rtol=3e-5,atol=3e-6)

    def test_common_initial_weights_and_total_conservation(self):
        cache=fixture();b,y,_=cache.batch(np.arange(3));prior=torch.full((4,4),.25)
        models=[SixViewModel((4,6,8),4,cache.ctx.means,v) for v in ['P3','P6','P6C']]
        for m in models:
            views,mu=m(b)
            for a in views.values():torch.testing.assert_close(a.sum((2,3)),mu)
            loss=loss_per_sample(views,mu,y,cache.means,cache.ctx.cfg,m.variant)
            self.assertTrue(torch.isfinite(loss).all());loss.mean().backward()
        for k in models[0].state_dict():torch.testing.assert_close(models[0].state_dict()[k],models[1].state_dict()[k])

    def test_consistency_zero_for_common_joint_and_positive_for_conflict(self):
        cache=fixture();_,y,_=cache.batch(np.arange(3))
        self.assertLess(float(consistency_per_sample(y).abs().max()),1e-7)
        changed=dict(y);changed['TX']=torch.zeros_like(y['TX']);changed['TX'][:,:,0,0]=1
        self.assertGreater(float(consistency_per_sample(changed).mean()),.01)

    def test_fixed_time_retains_spatial_margin(self):
        cache=fixture();_,y,_=cache.batch(np.arange(3));prior=torch.tensor([[.1,.2,.3,.4]]*4)
        f=fixed_time_views(y,prior)
        for k in VIEWS[3:]:torch.testing.assert_close(f[k].sum(2),y[k].sum(2))
        n=complete_or_counterfactual({**{k:v.numpy() for k,v in y.items()},'mu':y['XY'].sum((2,3)).numpy()},prior.numpy())
        for k in VIEWS:np.testing.assert_allclose(n[k],f[k].numpy(),rtol=1e-6)

    def test_microbatch_accumulation_and_partial_update(self):
        cache=fixture();a=SixViewModel((4,6,8),4,cache.ctx.means,'P6C');b=SixViewModel((4,6,8),4,cache.ctx.means,'P6C')
        oa=optimizer_for(a,cache.ctx.cfg);ob=optimizer_for(b,cache.ctx.cfg)
        sa=EagerStep(a,oa,cache,{'precision':'fp32','microbatch':4});sb=EagerStep(b,ob,cache,{'precision':'fp32','microbatch':2})
        for ids in [np.arange(4),np.arange(3),np.array([5])]:
            la=sa.step(ids);lb=sb.step(ids);torch.testing.assert_close(la,lb,rtol=1e-5,atol=1e-5)
            # Softmax中不可辨识的常数偏置会放大微小浮点梯度；同时核对真正预测。
            for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,rtol=1e-4,atol=5e-6)
            inp,_,_=cache.batch(ids);pa,_=a(inp);pb,_=b(inp)
            for k in pa:torch.testing.assert_close(pa[k],pb[k],rtol=2e-5,atol=1e-7)

    def test_optimizer_resume_next_update(self):
        cache=fixture();a=SixViewModel((4,6,8),4,cache.ctx.means,'P6C');oa=optimizer_for(a,cache.ctx.cfg)
        sa=EagerStep(a,oa,cache,{'precision':'fp32','microbatch':2});sa.step(np.arange(4))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'last.pt';save_pt(p,{'model':a.state_dict(),'optimizer':oa.state_dict()})
            b=SixViewModel((4,6,8),4,cache.ctx.means,'P6C');ob=optimizer_for(b,cache.ctx.cfg);saved=load_pt(p)
            b.load_state_dict(saved['model']);ob.load_state_dict(saved['optimizer'])
            sb=EagerStep(b,ob,cache,{'precision':'fp32','microbatch':2})
            sa.step(np.arange(3));sb.step(np.arange(3))
            for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_tied_coverage_has_no_cell_index_bias(self):
        p=np.ones((2,10,10));y=np.zeros_like(p);y[0,0,0]=1;y[1,9,9]=3
        result=coverage(p,y,.01);self.assertAlmostEqual(result['coverage'],.01)
        self.assertAlmostEqual(ap(y,p),.01)

    def test_lock_prevents_duplicate_runs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run.lock'
            with RunLock(p):
                with self.assertRaises(RuntimeError):
                    with RunLock(p):pass

    def test_training_loop_interrupt_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            ex={'precision':'fp32','microbatch':2,'cuda_graph':False}
            def context(folder):
                cache=fixture();ctx=cache.ctx;ctx.out=Path(d)/folder;ctx.identity='resume-test';ctx.smoke=True
                ctx.indices['validation']=np.array([4,5]);cache.prior=torch.full((4,4),.25)
                ctx.cfg.update(epochs=2,min_epochs=1,patience=5,min_delta=1e-7,checkpoint_seconds=60)
                return ctx,cache
            full,fc=context('full');train_one(full,fc,ex,'P6C',42,SimpleNamespace(requested=False))
            resumed,rc=context('resumed')
            with self.assertRaises(KeyboardInterrupt):train_one(resumed,rc,ex,'P6C',42,SimpleNamespace(requested=True))
            saved=load_pt(resumed.out/'models/P6C_seed42/last.pt');self.assertEqual(saved['next_offset'],4)
            train_one(resumed,rc,ex,'P6C',42,SimpleNamespace(requested=False))
            a=load_pt(full.out/'models/P6C_seed42/last.pt');b=load_pt(resumed.out/'models/P6C_seed42/last.pt')
            for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
            self.assertEqual(a['best'],b['best'])

    @unittest.skipUnless(torch.cuda.is_available(),'本地无CUDA；启动测速时会在用户GPU上执行更新等值检查')
    def test_cuda_graph_updates(self):
        cache=fixture('cuda');r=graph_check(cache.ctx,cache,{'precision':'fp32','microbatch':4,'cuda_graph':True})
        self.assertTrue(r['ok'],r)

if __name__=='__main__':unittest.main()
