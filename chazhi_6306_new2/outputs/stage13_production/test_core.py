"""边界、因果可用性、监督分解、真实梯度、精度和断点测试。合成张量仅用于软件测试。"""
import copy,tempfile,unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from .utils import *
from .dataset import Cache
from .network import FusionModel,loss_components,training_loss
from .production import sequence_features
from .runtime import EagerStep,optimizer_for,autocast
from .training import train_one,selection_better
from .evaluation import freeze_thresholds,alarm_metrics,time_counterfactual
from .targets import six_targets


def toy_cache():
    torch.manual_seed(17)
    cfg=read_json(PACKAGE/'config.json');cfg.update(effective_batch=2,microbatch_candidates=[1,2],epochs=2,min_epochs=1,patience=2,checkpoint_epochs=1)
    ctx=SimpleNamespace(shape=(4,6,8),h=2,means=np.array([1,2,1,.3],np.float32),cfg=cfg,
      prior=np.array([[.1,.2,.3,.4]]*4,np.float32),indices={'train':np.arange(7,13),'validation':np.arange(13,17)},identity='synthetic-test-only',smoke=True)
    cache=Cache.__new__(Cache);cache.ctx=ctx;cache.device=cache.storage=torch.device('cpu');cache.offsets=torch.arange(7,0,-1)
    cache.means=torch.tensor(ctx.means)
    field=torch.zeros(30,4,4,4,6,8)
    for d in range(30):field[d,d%4,d%4,d%4,d%6,d%8]=1+(d%3)
    cache.arrays={'grid':torch.rand(30,8,4,6,8),'global':torch.rand(30,8),'flags':torch.ones(30,3),
      'activity':torch.from_numpy(sequence_features(np.column_stack([np.arange(30)%4,np.ones(30)]),{'daily_q95_m':3.,'sum3_scale_m':9.,'sum7_scale_m':21.})),'XY':field.sum((2,3)),'XZ':field.sum((2,4)),'YZ':field.sum((2,5)),
      'TX':field.sum((3,4)),'TY':field.sum((3,5)),'TZ':field.sum((4,5))}
    ctx.counts=cache.arrays['XY'].sum((2,3)).numpy()
    return cache


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):self.cache=toy_cache();self.ctx=self.cache.ctx;self.b,self.y,_=self.cache.batch([8,11])
    def model(self,variant='P6_ACT'):return FusionModel(self.ctx.shape,2,self.ctx.means,variant,42,self.ctx.prior,self.ctx.cfg)
    def loss(self,m):return training_loss(m,self.b,self.y,self.cache.means,self.ctx.cfg,lambda:autocast('cpu','fp32'))[0].mean()

    def test_cpu_fp32_respects_legacy_autocast_dtype_constraint(self):
        original=torch.autocast
        def legacy_autocast(*args,**kwargs):
            kind=kwargs.get('device_type',args[0] if args else None)
            if kind=='cpu' and kwargs.get('dtype',torch.bfloat16)!=torch.bfloat16:
                raise RuntimeError('PyTorch 2.1 CPU fast_dtype only supports BF16 even when disabled')
            return original(*args,**kwargs)
        with patch.object(torch,'autocast',side_effect=legacy_autocast):
            self.loss(self.model()).backward()

    def test_fp32_disables_and_restores_outer_cpu_amp(self):
        a=torch.randn(4,4)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            self.assertEqual((a@a).dtype,torch.bfloat16)
            with autocast('cpu','fp32'):self.assertEqual((a@a).dtype,torch.float32)
            self.assertEqual((a@a).dtype,torch.bfloat16)

    def test_precision_mode_arguments_keep_cuda_amp_enabled(self):
        cases=[('cpu','fp32',torch.bfloat16,False),('cpu','bf16',torch.bfloat16,True),
               ('cuda:0','fp32',torch.float16,False),('cuda:0','fp16',torch.float16,True),
               ('cuda:0','bf16',torch.bfloat16,True)]
        for device,mode,dtype,enabled in cases:
            with self.subTest(device=device,mode=mode),patch.object(torch,'autocast',return_value=nullcontext()) as mocked:
                with autocast(device,mode):pass
                mocked.assert_called_once_with(device_type=torch.device(device).type,dtype=dtype,enabled=enabled)
        with self.assertRaisesRegex(ValueError,'CPU不使用FP16'):autocast('cpu','fp16')

    def test_all_groups_same_initial_forecast(self):
        ref,mu=self.model('P3_N')(self.b)
        for v in self.ctx.cfg['variants']:
            out,rate=self.model(v)(self.b);torch.testing.assert_close(rate,mu,rtol=0,atol=0)
            for k in VIEWS:torch.testing.assert_close(out[k],ref[k],rtol=1e-6,atol=1e-6)

    def test_six_totals_and_temporal_spatial_marginals(self):
        m=self.model()
        with torch.no_grad():
            for p in m.parameters():p.add_(torch.randn_like(p)*.03)
        out,mu=m(self.b)
        for k in VIEWS:torch.testing.assert_close(out[k].sum((2,3)),mu,rtol=2e-6,atol=1e-6)
        torch.testing.assert_close(out['TX'].sum(2),(out['XY'].sum(2)+out['XZ'].sum(2))/2)
        torch.testing.assert_close(out['TY'].sum(2),(out['XY'].sum(3)+out['YZ'].sum(2))/2)
        torch.testing.assert_close(out['TZ'].sum(2),(out['XZ'].sum(3)+out['YZ'].sum(3))/2)

    def test_no_target_or_future_input(self):
        before,_,_=self.cache.batch([8])
        for k in ['grid','global','flags']:self.cache.arrays[k][8:]=1000
        after,_,_=self.cache.batch([8])
        for k in before:torch.testing.assert_close(after[k],before[k],rtol=0,atol=0)

    def test_padding_mask_and_activity_contiguous(self):
        b,_,mask=self.cache.batch([8],pad_to=2)
        torch.testing.assert_close(mask,torch.tensor([1.,0.]));self.assertTrue(b['activity'].is_contiguous())

    def test_rate_mlp_really_fp32_under_autocast(self):
        m=self.model();seen=[]
        handle=m.rate_head[-1].register_forward_hook(lambda module,args,out:seen.append((args[0].dtype,out.dtype)))
        with torch.autocast('cpu',dtype=torch.bfloat16):_,mu=m(self.b)
        handle.remove();self.assertEqual(seen,[(torch.float32,torch.float32)]);self.assertEqual(mu.dtype,torch.float32)

    def test_empty_day_penalizes_rate_not_fake_shape(self):
        out,mu=self.model()(self.b);zero={k:torch.zeros_like(v) for k,v in self.y.items()}
        parts=loss_components(out,mu,zero)
        torch.testing.assert_close(parts['day'],mu)
        for k in ['space','time']:torch.testing.assert_close(parts[k],torch.zeros_like(mu),rtol=0,atol=0)

    def test_day_rate_scaling_cannot_improve_shape_losses(self):
        out,mu=self.model()(self.b);a=loss_components(out,mu,self.y)
        b=loss_components({k:v*3 for k,v in out.items()},mu*3,self.y)
        for k in ['space','time','consistency']:torch.testing.assert_close(a[k],b[k],atol=2e-6,rtol=2e-6)
        self.assertFalse(torch.allclose(a['day'],b['day']))

    def test_disabled_information_does_not_affect_N(self):
        m=self.model('P6_N')
        with torch.no_grad():
            for p in m.parameters():p.add_(torch.randn_like(p)*.05)
        a,mu=m(self.b);b=dict(self.b,activity=self.b['activity']*999);out,rate=m(b)
        torch.testing.assert_close(mu,rate,rtol=0,atol=0)
        for k in VIEWS:torch.testing.assert_close(a[k],out[k],rtol=0,atol=0)

    def test_missing_auxiliary_is_neutral_after_training(self):
        a=self.model('P6_N');b=self.model('P6_ACT')
        with torch.no_grad():
            for p in a.parameters():p.add_(torch.randn_like(p)*.05)
        b.load_state_dict(a.state_dict());inputs=copy.deepcopy(self.b)
        inputs['activity'].zero_()
        oa,ma=a(inputs);ob,mb=b(inputs)
        torch.testing.assert_close(ma,mb,rtol=0,atol=0)
        for k in VIEWS:torch.testing.assert_close(oa[k],ob[k],rtol=0,atol=0)

    def test_auxiliary_time_and_encoder_receive_gradients(self):
        m=self.model();runner=EagerStep(m,optimizer_for(m,self.ctx.cfg),self.cache,{'precision':'fp32','microbatch':2})
        for _ in range(3):runner.step([8,11])
        m.zero_grad(set_to_none=True);self.loss(m).backward()
        for module in (m.grid_encoder,m.temporal,m.condition,m.activity_rate,m.heads['TX'],m.rate_head):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None),0)

    def test_microbatch_matches_full_update(self):
        a=self.model();b=self.model()
        EagerStep(a,optimizer_for(a,self.ctx.cfg),self.cache,{'precision':'fp32','microbatch':2}).step([8,11])
        EagerStep(b,optimizer_for(b,self.ctx.cfg),self.cache,{'precision':'fp32','microbatch':1}).step([8,11])
        for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,rtol=2e-5,atol=2e-6)

    def test_time_counterfactual_preserves_space_and_rate(self):
        v,mu=self.model()(self.b);p={k:a.detach().numpy() for k,a in v.items()};p['mu']=mu.detach().numpy()
        q=time_counterfactual(p,np.ones((4,4))/4)
        for k in VIEWS[:3]:np.testing.assert_array_equal(p[k],q[k])
        for k in VIEWS[3:]:np.testing.assert_allclose(p[k].sum(2),q[k].sum(2),rtol=1e-6)

    def test_selection_and_threshold_rules(self):
        self.assertTrue(selection_better((.2,.3,.01),(.3,.2,.9)))
        self.assertFalse(selection_better((.4,.1,1.),(.3,.2,.1)))
        rules=freeze_thresholds([0,1,0,1],[.1,.2,.2,.3],[.25])
        self.assertLessEqual(rules['val_alarm_0.25']['validation']['alarm_fraction'],.25)

    def test_clock_boundaries_and_axes(self):
        e=pd.DataFrame({'timestamp':pd.to_datetime(['2023-01-01 05:59:59+08:00','2023-01-01 06:00:00+08:00','2023-01-01 18:00:00+08:00']),
                        'band':[0,3,3],'ix_new':[1,2,2],'iy_new':[2,3,3],'iz_new':[1,2,2]})
        t=six_targets(e,self.ctx.shape)
        self.assertEqual(t['TX'][0,0,1],1);self.assertEqual(t['TX'][3,1,2],1);self.assertEqual(t['TZ'][3,3,2],1)
        for v in t.values():self.assertEqual(v.sum(),3)

    def test_exact_resume_after_one_optimizer_step(self):
        with tempfile.TemporaryDirectory() as td:
            ex={'precision':'fp32','microbatch':2,'cuda_graph':False};ctx=self.ctx;ctx.out=Path(td)/'whole';ctx.out.mkdir()
            train_one(ctx,self.cache,ex,'P6_ACT',42,SimpleNamespace(requested=False))
            full=load_checkpoint(ctx.out/'models/P6_ACT_seed42/last.pt')
            ctx.out=Path(td)/'resume';ctx.out.mkdir();stop=SimpleNamespace(requested=False);original=EagerStep.step
            def interrupt(runner,ids):
                result=original(runner,ids);stop.requested=True;return result
            with patch.object(EagerStep,'step',interrupt),self.assertRaises(KeyboardInterrupt):train_one(ctx,self.cache,ex,'P6_ACT',42,stop)
            train_one(ctx,self.cache,ex,'P6_ACT',42,SimpleNamespace(requested=False))
            resumed=load_checkpoint(ctx.out/'models/P6_ACT_seed42/last.pt')
            for k in full['model']:torch.testing.assert_close(full['model'][k],resumed['model'][k],rtol=0,atol=0)

    def test_checkpoint_does_not_replace_locked_pt(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'last.pt';p.write_bytes(b'legacy-locked')
            save_checkpoint(p,{'model':{'x':torch.tensor([1.])}})
            save_checkpoint(p,{'model':{'x':torch.tensor([2.])}})
            self.assertEqual(p.read_bytes(),b'legacy-locked')
            self.assertEqual(load_checkpoint(p)['model']['x'].item(),2)

    def test_activity_rate_head_really_fp32(self):
        m=self.model();seen=[]
        handle=m.activity_rate[-1].register_forward_hook(lambda module,args,out:seen.append((args[0].dtype,out.dtype)))
        with torch.autocast('cpu',dtype=torch.bfloat16):m(self.b)
        handle.remove();self.assertEqual(seen,[(torch.float32,torch.float32)])

    def test_activity_changes_trained_forecast(self):
        m=self.model();runner=EagerStep(m,optimizer_for(m,self.ctx.cfg),self.cache,{'precision':'fp32','microbatch':2})
        for _ in range(4):runner.step([8,11])
        _,original=m(self.b);altered=copy.deepcopy(self.b);altered['activity'][:,:,:5]=0
        _,changed=m(altered);self.assertGreater(float((original-changed).abs().max()),1e-7)

if __name__=='__main__':unittest.main(verbosity=2)
