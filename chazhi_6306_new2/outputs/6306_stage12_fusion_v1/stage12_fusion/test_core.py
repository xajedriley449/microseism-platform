"""边界、因果可用性、监督分解、真实梯度、精度和断点测试。合成张量仅用于软件测试。"""
import copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from .utils import *
from .dataset import Cache
from .network import FusionModel,loss_components,training_loss
from .auxiliary import mining_fields,geology_fields,prepare_aux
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
    cache.means=torch.tensor(ctx.means);cache.geology=torch.rand(8,2,3,4);cache.geology[:5]/=cache.geology[:5].sum(0);cache.geology[6]=1
    field=torch.zeros(30,4,4,4,6,8)
    for d in range(30):field[d,d%4,d%4,d%4,d%6,d%8]=1+(d%3)
    cache.arrays={'grid':torch.rand(30,8,4,6,8),'global':torch.rand(30,8),'flags':torch.ones(30,3),
      'mining':torch.rand(30,3,2,3,4),'XY':field.sum((2,3)),'XZ':field.sum((2,4)),'YZ':field.sum((2,5)),
      'TX':field.sum((3,4)),'TY':field.sum((3,5)),'TZ':field.sum((4,5))}
    cache.arrays['mining'][:,2]=1;ctx.counts=cache.arrays['XY'].sum((2,3)).numpy()
    return cache


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):self.cache=toy_cache();self.ctx=self.cache.ctx;self.b,self.y,_=self.cache.batch([8,11])
    def model(self,variant='P6_MG'):return FusionModel(self.ctx.shape,2,self.ctx.means,variant,42,self.ctx.prior,self.ctx.cfg)
    def loss(self,m):return training_loss(m,self.b,self.y,self.cache.means,self.ctx.cfg,lambda:autocast('cpu','fp32'))[0].mean()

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
        for k in ['grid','global','flags','mining']:self.cache.arrays[k][8:]=1000
        after,_,_=self.cache.batch([8])
        for k in before:torch.testing.assert_close(after[k],before[k],rtol=0,atol=0)

    def test_padding_mask_and_geology_contiguous(self):
        b,_,mask=self.cache.batch([8],pad_to=2)
        torch.testing.assert_close(mask,torch.tensor([1.,0.]));self.assertTrue(b['geology'].is_contiguous())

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
        a,mu=m(self.b);b=dict(self.b,mining=self.b['mining']*999,geology=self.b['geology']*999);out,rate=m(b)
        torch.testing.assert_close(mu,rate,rtol=0,atol=0)
        for k in VIEWS:torch.testing.assert_close(a[k],out[k],rtol=0,atol=0)

    def test_missing_auxiliary_is_neutral_after_training(self):
        a=self.model('P6_N');b=self.model('P6_MG')
        with torch.no_grad():
            for p in a.parameters():p.add_(torch.randn_like(p)*.05)
        b.load_state_dict(a.state_dict());inputs=copy.deepcopy(self.b)
        inputs['mining'].zero_();inputs['geology'].zero_();inputs['geology'][:,4]=1
        oa,ma=a(inputs);ob,mb=b(inputs)
        torch.testing.assert_close(ma,mb,rtol=0,atol=0)
        for k in VIEWS:torch.testing.assert_close(oa[k],ob[k],rtol=0,atol=0)

    def test_auxiliary_time_and_encoder_receive_gradients(self):
        m=self.model();runner=EagerStep(m,optimizer_for(m,self.ctx.cfg),self.cache,{'precision':'fp32','microbatch':2})
        for _ in range(3):runner.step([8,11])
        m.zero_grad(set_to_none=True);self.loss(m).backward()
        for module in (m.grid_encoder,m.temporal,m.condition,m.heads['TX'],m.rate_head):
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
            train_one(ctx,self.cache,ex,'P6_MG',42,SimpleNamespace(requested=False))
            full=load_checkpoint(ctx.out/'models/P6_MG_seed42/last.pt')
            ctx.out=Path(td)/'resume';ctx.out.mkdir();stop=SimpleNamespace(requested=False);original=EagerStep.step
            def interrupt(runner,ids):
                result=original(runner,ids);stop.requested=True;return result
            with patch.object(EagerStep,'step',interrupt),self.assertRaises(KeyboardInterrupt):train_one(ctx,self.cache,ex,'P6_MG',42,stop)
            train_one(ctx,self.cache,ex,'P6_MG',42,SimpleNamespace(requested=False))
            resumed=load_checkpoint(ctx.out/'models/P6_MG_seed42/last.pt')
            for k in full['model']:torch.testing.assert_close(full['model'][k],resumed['model'][k],rtol=0,atol=0)


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.domain={'min_xyz_m':[0,0,0],'max_xyz_m':[4,4,4],'cell_xyz_m':[1,1,1],'shape_xyz':[4,4,4]}
        self.days=list(pd.date_range('2023-01-02',periods=3))
    def test_mining_cutoff_lag_and_geometry(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'m.csv'
            rows=[dict(source_day='2023-01-01',face_u_m=1,v_min_m=1,v_max_m=3,available_at='2023-01-03T00:00:00+08:00',position_valid=True,source='verified row 1'),
                  dict(source_day='2023-01-02',face_u_m=2,v_min_m=1,v_max_m=3,available_at='2023-01-05T00:00:00+08:00',position_valid=True,source='verified row 2')]
            pd.DataFrame(rows).to_csv(p,index=False);a,t=mining_fields(p,self.days,self.domain,(4,4,4))
            self.assertEqual(t[0]['status'],'available');self.assertEqual(t[1]['status'],'not_yet_available');self.assertEqual(t[2]['status'],'missing_record')
            self.assertAlmostEqual(a[0,1,0,1,0],-.0005);self.assertAlmostEqual(a[0,0,0,1,0],.0005);self.assertFalse(a[1:].any())
            rows[1]['face_u_m']=999;pd.DataFrame(rows).to_csv(p,index=False);b,_=mining_fields(p,self.days,self.domain,(4,4,4));np.testing.assert_array_equal(a,b)
            rows[0]['available_at']='2023-01-03 00:00:00';pd.DataFrame(rows).to_csv(p,index=False)
            with self.assertRaises(ValueError):mining_fields(p,self.days,self.domain,(4,4,4))

    def test_missing_mining_preserves_invalid_marker(self):
        with tempfile.TemporaryDirectory() as td:
            a,t=mining_fields(Path(td)/'absent.csv',self.days,self.domain,(2,2,2))
            self.assertFalse(a.any());self.assertTrue(all(r['status']=='missing_record' for r in t))

    def test_geology_grid_alignment_and_conditional_policy(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'g.npz';a=np.zeros((8,4,4,4),np.float32);a[4]=1
            arrays=dict(static_features=a,x_edges_m=np.arange(5),y_edges_m=np.arange(5),z_edges_m=np.arange(5),conditional_only=np.array(True))
            np.savez(p,**arrays);summary={'z_datum_verified':False,'geology_as_of_availability_verified':False}
            _,i=geology_fields(p,self.domain,(2,2,2),summary,'verified_only');self.assertFalse(i['ready'])
            g,i=geology_fields(p,self.domain,(2,2,2),summary,'conditional');self.assertTrue(i['ready']);self.assertEqual(i['mean_unknown_fraction'],1)
            arrays['x_edges_m']=np.arange(5)+1;np.savez(p,**arrays)
            with self.assertRaisesRegex(ValueError,'坐标'):geology_fields(p,self.domain,(2,2,2),summary,'conditional')

    def test_checkpoint_does_not_replace_locked_pt(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'last.pt';p.write_bytes(b'legacy-locked')
            save_checkpoint(p,{'model':{'x':torch.tensor([1.])}})
            save_checkpoint(p,{'model':{'x':torch.tensor([2.])}})
            self.assertEqual(p.read_bytes(),b'legacy-locked');self.assertEqual(load_checkpoint(p)['model']['x'].item(),2)

    def test_real_records_enable_full_matrix_and_change_fingerprint(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);cfg=read_json(PACKAGE/'config.json')
            cfg.update(mining_file='mining.csv',geology_file='geology.npz')
            dates=list(pd.date_range('2023-01-02',periods=20))
            rows=[]
            for i,frame in enumerate(dates):
                rows.append(dict(source_day=str((frame-pd.Timedelta(days=1)).date()),face_u_m=i*.1,v_min_m=1,v_max_m=3,
                                 available_at=frame.tz_localize('Asia/Shanghai').isoformat(),position_valid=True,source=f'test-source-row-{i}'))
            a=np.zeros((8,4,4,4),np.float32);a[0]=1
            np.savez(root/'geology.npz',static_features=a,x_edges_m=np.arange(5),y_edges_m=np.arange(5),z_edges_m=np.arange(5),conditional_only=True)
            write_json(root/'summary.json',{'z_datum_verified':False,'geology_as_of_availability_verified':False})
            cat=SimpleNamespace(domain=self.domain,coarse=(2,2,2),paths={'stage04_summary':root/'summary.json'})
            ctx=SimpleNamespace(root=root,cfg=cfg,calendar=dates,cat=cat,indices={'train':np.array([7,8]),'validation':np.array([11]),'test':np.array([15])})
            _,_,_,missing,hash0=prepare_aux(ctx)
            self.assertFalse(missing['mining']['ready']);self.assertEqual(sum(g['enabled'] for g in missing['groups']),4)
            pd.DataFrame(rows).to_csv(root/'mining.csv',index=False)
            _,_,_,ready,hash1=prepare_aux(ctx)
            self.assertTrue(ready['mining']['ready']);self.assertTrue(all(g['enabled'] for g in ready['groups']))
            self.assertNotEqual(hash0,hash1)


if __name__=='__main__':unittest.main(verbosity=2)
