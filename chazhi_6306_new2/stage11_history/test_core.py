"""数据边界、泄漏、共享梯度、选模/阈值与断点回归测试；小张量仅用于测试。"""
import copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from .utils import *
from .dataset import Cache,mask_slots
from .network import HistoryModel,mask_inputs,training_loss
from .forecast import SixViewModel,loss_per_sample
from .runtime import EagerStep,optimizer_for,autocast
from .evaluation import daily_metrics,freeze_thresholds,alarm_metrics
from .training import selection_better,train_one
from .targets import six_targets

def toy_cache():
    torch.manual_seed(17);cfg=read_json(PACKAGE/'config.json');cfg.update(effective_batch=2,microbatch_candidates=[1,2])
    ctx=SimpleNamespace(shape=(6,8,10),h=2,means=np.array([1,2,1,.3],np.float32),cfg=cfg,indices={'train':np.arange(7,12)})
    cache=Cache.__new__(Cache);cache.ctx=ctx;cache.device=cache.storage=torch.device('cpu');cache.offsets=torch.arange(7,0,-1)
    cache.means=torch.tensor(ctx.means);cache.valid=torch.ones(30);cache.set_epoch(42,1)
    field=torch.zeros(30,4,4,6,8,10)
    for d in range(30):field[d,d%4,d%4,d%6,d%8,d%10]=1+(d%3)
    cache.arrays={'grid':torch.rand(30,8,6,8,10),'global':torch.rand(30,8),'flags':torch.ones(30,3),
      'XY':field.sum((2,3)),'XZ':field.sum((2,4)),'YZ':field.sum((2,5)),
      'TX':field.sum((3,4)),'TY':field.sum((3,5)),'TZ':field.sum((4,5))}
    return cache

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):self.cache=toy_cache();self.ctx=self.cache.ctx;self.b,self.y,_=self.cache.batch([8,9])
    def model(self,variant='R2_reconstruct'):return HistoryModel(self.ctx.shape,2,self.ctx.means,variant,42)
    def loss(self,m,y=None,cfg=None):return training_loss(m,self.b,y or self.y,self.cache.means,cfg or self.ctx.cfg,lambda:autocast('cpu','fp32'))[0].mean()

    def test_clean_matches_original_p6(self):
        old=SixViewModel(self.ctx.shape,2,self.ctx.means,'P6',42);new=self.model()
        # 随机化共同参数后再比较，防止均匀初始化掩盖编码/池化错误。
        with torch.no_grad():
            for p in old.parameters():p.add_(torch.randn_like(p)*.02)
        state=new.state_dict();state.update(old.state_dict());new.load_state_dict(state)
        a,mu=old(self.b);b,nu=new(self.b)
        torch.testing.assert_close(mu,nu,rtol=0,atol=0)
        for k in VIEWS:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)

    def test_all_arms_have_same_initial_forecast(self):
        a=self.model('R0_clean').state_dict()
        for variant in ['R1_mask','R2_reconstruct']:
            for k,v in self.model(variant).state_dict().items():torch.testing.assert_close(v,a[k],rtol=0,atol=0)

    def test_mask_hides_all_event_derived_fields(self):
        masked=mask_inputs(self.b);indices=self.b['hidden_day'].bool()
        for k in ['grid','global','flags']:
            self.assertTrue(torch.all(masked[k][indices]==0));self.assertTrue(torch.equal(masked[k][~indices],self.b[k][~indices]))
            changed={k:v.clone() for k,v in self.b.items()};changed[k][indices]=100000
            torch.testing.assert_close(mask_inputs(changed)[k],masked[k],rtol=0,atol=0)
        self.assertEqual(masked['hidden_day'].sum().item(),2)

    def test_masked_predictions_ignore_hidden_truth(self):
        m=self.model()
        with torch.no_grad():
            for p in m.parameters():p.add_(torch.randn_like(p)*.03)
        changed={k:v.clone() for k,v in self.b.items()};mask=self.b['hidden_day'].bool()
        for k in ['grid','global','flags']:changed[k][mask]=999
        a,mu=m(self.b,'reconstruction');b,nu=m(changed,'reconstruction')
        torch.testing.assert_close(mu,nu,rtol=0,atol=0)
        for k in VIEWS:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)

    def test_future_days_never_enter_input(self):
        before,y,_=self.cache.batch([8]);self.cache.arrays['grid'][8:]=1000;self.cache.arrays['global'][8:]=1000;self.cache.arrays['flags'][8:]=1000
        after,_,_=self.cache.batch([8])
        for k in before:torch.testing.assert_close(before[k],after[k],rtol=0,atol=0)

    def test_mask_deterministic_across_batch_split(self):
        ids=np.arange(7,100);a=mask_slots(ids,42,3);b=np.r_[mask_slots(ids[:23],42,3),mask_slots(ids[23:],42,3)]
        np.testing.assert_array_equal(a,b);self.assertTrue(np.any(a!=mask_slots(ids,42,4)))

    def test_reconstruction_target_is_exact_hidden_day(self):
        ids=np.array([8,9]);slot=mask_slots(ids,42,1);hidden=ids-7+slot
        for k in VIEWS:torch.testing.assert_close(self.y['rec_'+k],self.cache.arrays[k][hidden],rtol=0,atol=0)
        _,_,mask=self.cache.batch([8],pad_to=2);torch.testing.assert_close(mask,torch.tensor([1.,0.]))

    def test_gamma_zero_matches_mask_only_gradients(self):
        a=self.model('R1_mask');b=self.model();cfg={**self.ctx.cfg,'reconstruction_weight':0}
        self.loss(a).backward();self.loss(b,cfg=cfg).backward()
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(torch.zeros_like(p) if p.grad is None else p.grad,torch.zeros_like(q) if q.grad is None else q.grad,rtol=0,atol=0)

    def test_reconstruction_backpropagates_into_encoder_and_rate(self):
        m=self.model();opt=optimizer_for(m,self.ctx.cfg);runner=EagerStep(m,opt,self.cache,{'precision':'fp32','microbatch':2})
        runner.step([8,9]);m.zero_grad(set_to_none=True)
        views,mu=m(self.b,'reconstruction');target={k:self.y['rec_'+k] for k in VIEWS}
        loss_per_sample(views,mu,target,self.cache.means,self.ctx.cfg,'P6').mean().backward()
        for name,module in [('encoder',m.grid_encoder),('temporal',m.temporal),('rate',m.rate_head),('query',m.reconstruction_query)]:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None),0,name)

    def test_reconstruction_labels_cannot_change_control_loss(self):
        changed={k:(v+100 if k.startswith('rec_') else v) for k,v in self.y.items()}
        for variant in ['R0_clean','R1_mask']:
            m=self.model(variant);torch.testing.assert_close(self.loss(m),self.loss(m,changed),rtol=0,atol=0)

    def test_six_views_share_daily_count(self):
        for mode in ['clean','masked','reconstruction']:
            a,mu=self.model()(self.b,mode)
            for k in VIEWS:torch.testing.assert_close(a[k].sum((2,3)),mu,rtol=1e-6,atol=1e-6)

    def test_time_bins_and_projection_axes(self):
        frame=pd.DataFrame({'timestamp':pd.to_datetime(['2023-01-01 00:00:00+08:00','2023-01-01 05:59:59+08:00',
          '2023-01-01 06:00:00+08:00','2023-01-01 12:00:00+08:00','2023-01-01 18:00:00+08:00','2023-01-01 23:59:59+08:00']),
          'band':[3]*6,'ix_new':[2]*6,'iy_new':[1]*6,'iz_new':[0]*6})
        targets=six_targets(frame,(6,8,10))
        for key in VIEWS:self.assertEqual(float(targets[key][3].sum()),6)
        np.testing.assert_array_equal(targets['TX'][3,:,2],[2,1,1,2]);self.assertEqual(targets['XY'][3,1,2],6)

    def test_invalid_history_has_no_reconstruction_loss(self):
        y={**self.y,'reconstruction_valid':torch.zeros(2)};a=self.model();b=self.model('R1_mask')
        torch.testing.assert_close(self.loss(a,y),self.loss(b,y),rtol=0,atol=0)

    def test_microbatch_accumulation_matches_full_batch(self):
        a=self.model();b=self.model();o1=optimizer_for(a,self.ctx.cfg);o2=optimizer_for(b,self.ctx.cfg)
        EagerStep(a,o1,self.cache,{'precision':'fp32','microbatch':1}).step([8,9])
        EagerStep(b,o2,self.cache,{'precision':'fp32','microbatch':2}).step([8,9])
        for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,rtol=1e-5,atol=2e-7)

    def test_training_resume_from_mid_epoch(self):
        ex={'precision':'fp32','microbatch':1,'cuda_graph':False};stop=SimpleNamespace(requested=False)
        self.ctx.identity='test';self.ctx.smoke=True;self.ctx.cfg.update(epochs=2,min_epochs=2,patience=2,checkpoint_epochs=1)
        self.ctx.indices['validation']=np.arange(12,18);self.ctx.counts=self.cache.arrays['XY'].sum((2,3)).numpy()
        with tempfile.TemporaryDirectory() as d:
            self.ctx.out=Path(d)/'continuous';train_one(self.ctx,self.cache,ex,'R2_reconstruct',42,stop)
            expected=load_checkpoint(self.ctx.out/'models/R2_reconstruct_seed42/last.pt')
            self.ctx.out=Path(d)/'resumed';original=EagerStep.step
            def interrupt_after_step(runner,ids):
                loss=original(runner,ids);stop.requested=True;return loss
            with patch.object(EagerStep,'step',interrupt_after_step):
                with self.assertRaises(KeyboardInterrupt):train_one(self.ctx,self.cache,ex,'R2_reconstruct',42,stop)
            stop.requested=False;train_one(self.ctx,self.cache,ex,'R2_reconstruct',42,stop)
            actual=load_checkpoint(self.ctx.out/'models/R2_reconstruct_seed42/last.pt')
            for k,v in expected['model'].items():torch.testing.assert_close(v,actual['model'][k],rtol=0,atol=0)
            self.assertEqual(expected['best'],actual['best']);self.assertEqual(expected['next_epoch'],actual['next_epoch'])

    def test_resume_exact_optimizer_update(self):
        ex={'precision':'fp32','microbatch':1};m=self.model();o=optimizer_for(m,self.ctx.cfg);runner=EagerStep(m,o,self.cache,ex)
        runner.step([8,9])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'last.pt';save_checkpoint(path,{'model':m.state_dict(),'optimizer':o.state_dict()})
            self.cache.set_epoch(42,2);runner.step([10,11])
            resumed=self.model();opt=optimizer_for(resumed,self.ctx.cfg);state=load_checkpoint(path);resumed.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
            EagerStep(resumed,opt,self.cache,ex).step([10,11])
            for a,b in zip(m.parameters(),resumed.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_checkpoint_immutable_and_corruption_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'last.pt';first=save_checkpoint(p,{'a':torch.tensor(1)});old=first.read_bytes();second=save_checkpoint(p,{'a':torch.tensor(2)})
            self.assertEqual(first.read_bytes(),old);self.assertNotEqual(first,second);self.assertEqual(load_checkpoint(p)['a'].item(),2)
            second.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):load_checkpoint(p)

    def test_transient_windows_replace_retry(self):
        err=PermissionError(13,'locked');err.winerror=5
        with patch('os.replace',side_effect=[err,None]) as replace,patch('time.sleep'):
            replace_retry('a','b');self.assertEqual(replace.call_count,2)

    def test_bare_cuda_uses_integer_index(self):
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.set_device') as setter,patch('torch.cuda.set_per_process_memory_fraction'):
            self.assertEqual(str(configure_device('cuda',.8)),'cuda:0');setter.assert_called_once_with(0)

    def test_selection_prefers_ap_then_brier(self):
        self.assertTrue(selection_better((.2,.3),(.1,.1)));self.assertFalse(selection_better((.1,.1),(.2,.3)))
        self.assertTrue(selection_better((.2,.1),(.2,.3)))

    def test_thresholds_do_not_break_ties_to_fake_budget(self):
        rules=freeze_thresholds([0,1,0,1],np.ones(4),[.25]);self.assertIsNone(rules['val_alarm_0.25']['threshold'])
        self.assertEqual(alarm_metrics([0,1,0,1],np.ones(4),None)['alarm_days'],0)
        metrics=daily_metrics([0,1,0,1],[.1,.9,.1,.9]);self.assertEqual(metrics['days'],4);self.assertEqual(metrics['daily_AP'],1)

if __name__=='__main__':unittest.main(verbosity=2)
