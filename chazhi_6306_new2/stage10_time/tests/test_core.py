import copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from stage10_time.data import Cache,Context,histories,build_raw
from stage10_time.network import TimeHead,loss_per_sample
from stage10_time.runtime import EagerStep,optimizer_for,graph_check
from stage10_time.training import select_epoch,train_job
from stage10_time.evaluation import combine,mixture,temperature,select_parameter,daily_time_metrics,recent_prior
from stage10_time.metrics import coverage
from stage10_time.utils import read_json,PACKAGE,configure_device,load_checkpoint,checkpoint_path
from stage10_time.checkpoint_io import save_checkpoint,replace_retry

torch.set_num_threads(2)

def fixture(folder=None,device='cpu'):
    cfg=read_json(PACKAGE/'config.json');cfg.update(hidden_channels=4,effective_batch=4,validation_interval=1,max_epochs=2)
    raw=np.zeros((40,3,8,4,5),np.float32);rng=np.random.default_rng(2)
    for d in range(40):
        for c in range(4):
            t=int(rng.integers(4))
            for a,l in enumerate((5,4,3)):
                j=int(rng.integers(l));raw[d,a,c,t,j]+=1;raw[d,a,c+4,t,j]+=10**c
    ctx=SimpleNamespace(cfg=cfg,raw=raw,flags=np.zeros((40,3),np.float32),lengths=(5,4,3),L=5,
      calendar=pd.date_range('2020-01-01',periods=40),counts=raw[:,0,:4].sum((2,3)),
      identity='synthetic-unit-test',smoke=True,out=Path(folder or '.'),indices={'train':np.arange(7,20)})
    ctx.stats=lambda ids:Context.stats(ctx,ids)
    stats=ctx.stats(ctx.indices['train']);cache=Cache(ctx,torch.device(device))
    return ctx,stats,cache

class DataTests(unittest.TestCase):
    def test_hour_erasure_and_daily_conservation(self):
        ctx,_,_=fixture();ids=[10,15];a=histories(ctx.raw,ids,'T1_daily');b=histories(ctx.raw,ids,'T2_hourly')
        np.testing.assert_allclose(a.reshape(2,3,8,7,4,5).sum(4),b.reshape(2,3,8,7,4,5).sum(4))
        changed=np.roll(ctx.raw,1,axis=3)
        np.testing.assert_array_equal(a,histories(changed,ids,'T1_daily'))
        self.assertFalse(np.array_equal(b,histories(changed,ids,'T2_hourly')))
    def test_history_never_reads_current_or_future(self):
        ctx,stats,cache=fixture();x,y,_=cache.batch([12],'T2_hourly',stats)
        cache.raw[12:]+=200
        x2,y2,_=cache.batch([12],'T2_hourly',stats)
        torch.testing.assert_close(x,x2,rtol=0,atol=0);self.assertFalse(torch.equal(y,y2))
    def test_scaler_prior_ignore_future(self):
        ctx,stats,_=fixture();ctx.raw[20:]+=5000
        self.assertEqual(stats,ctx.stats(np.arange(7,20)))
    def test_tensor_features_match_numpy_history(self):
        ctx,stats,cache=fixture();ids=[11,15]
        for name in ['T1_daily','T2_hourly']:
            x,y,mask=cache.batch(ids,name,stats,pad_to=4)
            expected=np.log1p(histories(ctx.raw,ids,name))/np.array(stats['local_scale'])[None,None,:,None,None]
            np.testing.assert_allclose(x[:2,:,:8].numpy(),expected,rtol=1e-6,atol=1e-7)
            np.testing.assert_array_equal(y[:2].numpy(),ctx.raw[ids,:,:4]);self.assertEqual(mask.tolist(),[1,1,0,0])
    def test_time_boundaries_energy_counts_and_invalid_days(self):
        ts=pd.to_datetime(['2023-09-10T02:57:00+08:00','2023-09-10T06:00:00+08:00','2023-09-10T12:00:00+08:00','2023-09-10T18:00:00+08:00','2023-09-11T00:00:00+08:00'])
        e=pd.DataFrame({'day':ts.strftime('%Y-%m-%d'),'time_bin':ts.hour//6,'energy_j':[1e5]*5,'band':[3]*5,
          'inside':[True]*5,'ix_new':[0]*5,'iy_new':[0]*5,'iz_new':[0]*5})
        raw=build_raw(e,pd.date_range('2023-09-10',periods=2),(2,2,2),{'2023-09-11':'invalid'})
        np.testing.assert_array_equal(raw[0,:,3,:,0],np.ones((3,4)));self.assertEqual(raw[1].sum(),0)
    def test_recent_prior_strictly_past(self):
        ctx,s,_=fixture();p=recent_prior(ctx,[20],s['prior']);ctx.raw[20:]+=1000
        np.testing.assert_array_equal(p,recent_prior(ctx,[20],s['prior']))

class ModelTests(unittest.TestCase):
    def test_prior_initialization_and_floor(self):
        ctx,s,cache=fixture();m=TimeHead(s,ctx.cfg,ctx.lengths,42);x,y,_=cache.batch([12],'T2_hourly',s)
        p=m(x);pi=m.prior.expand_as(p);torch.testing.assert_close(p,pi)
        with torch.no_grad():m.output.bias.copy_(torch.linspace(-50,50,16))
        p=m(x);torch.testing.assert_close(p.sum(3),torch.ones_like(p.sum(3)))
        self.assertTrue(bool((p>=ctx.cfg['prior_floor']*pi).all()))
        self.assertTrue(bool(torch.isfinite(loss_per_sample(m,p,y)).all()))
    def test_parameters_identical_for_matched_inputs(self):
        ctx,s,_=fixture();a=TimeHead(s,ctx.cfg,ctx.lengths,42);b=TimeHead(s,ctx.cfg,ctx.lengths,42)
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
    def test_gradient_accumulation_matches_full_effective_batch(self):
        ctx,s,c=fixture();a=TimeHead(s,ctx.cfg,ctx.lengths,4);b=TimeHead(s,ctx.cfg,ctx.lengths,4)
        ra=EagerStep(a,optimizer_for(a,ctx.cfg),c,{'precision':'fp32','microbatch':2},'T2_hourly',s)
        rb=EagerStep(b,optimizer_for(b,ctx.cfg),c,{'precision':'fp32','microbatch':4},'T2_hourly',s)
        for ids in [[9,10,11,12],[13,14,15]]:ra.step(ids);rb.step(ids)
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,atol=3e-7,rtol=1e-5)
    @unittest.skipUnless(torch.cuda.is_available(),'本机无CUDA；正式启动时脚本自动进行GPU数值对照')
    def test_cuda_graph_two_update_equivalence(self):
        ctx,s,c=fixture(device='cuda:0');r=graph_check(ctx,c,{'precision':'fp32','microbatch':4,'cuda_graph':True},s,ctx.indices['train'])
        self.assertTrue(r['ok'],r)

class EvaluationTests(unittest.TestCase):
    def test_combine_preserves_all_frozen_spatial_values(self):
        rng=np.random.default_rng(5);source={'mu':rng.random((2,4)).astype('float32')}
        for k,shape in zip(['XY','XZ','YZ','TX','TY','TZ'],[(4,5),(3,5),(3,4),(4,5),(4,4),(4,3)]):source[k]=rng.random((2,4,*shape)).astype('float32')
        p=rng.random((2,3,4,4,5));p/=p.sum(3,keepdims=True);out=combine(source,p,(5,4,3))
        for k in ['XY','XZ','YZ','mu']:np.testing.assert_array_equal(out[k],source[k])
        for k in ['TX','TY','TZ']:np.testing.assert_allclose(out[k].sum(2),source[k].sum(2),rtol=2e-6)
    def test_uniform_tie_correctly_scores_quarter(self):
        pred={'mu':np.ones((1,4))};truth={}
        for k in ['TX','TY','TZ']:
            pred[k]=np.ones((1,4,4,2));truth[k]=np.zeros((1,4,4,2));truth[k][0,3,0,0]=1
        rows,q=daily_time_metrics(pred,truth)
        self.assertAlmostEqual(rows[3]['daily_time_top1_expected_hit'],.25);self.assertAlmostEqual(rows[3]['daily_time_NLL'],np.log(4))
        cov=coverage(np.ones((1,4,2)),truth['TX'][:,3],.25);self.assertEqual(cov['coverage'],.25)
    def test_mixture_zero_and_conservative_selection(self):
        pi=np.array([[.1,.2,.3,.4]]*4,dtype='float32');p=np.broadcast_to(pi[None,None,:,:,None],(2,3,4,4,5)).copy()
        np.testing.assert_array_equal(mixture(p,pi,[0]*4),p)
        y=np.ones_like(p);r=select_parameter([0,.5,1],[p],y,lambda z,a:mixture(z,pi,a),0)
        self.assertEqual(r['selected'],[0]*4)
        zero=select_parameter([0,.5,1],[p],y*0,lambda z,a:mixture(z,pi,a),0);self.assertEqual(zero['selected'],[0]*4)
    def test_temperature_preserves_rank_and_normalization(self):
        p=np.broadcast_to(np.array([.1,.2,.3,.4])[None,None,None,:,None],(1,3,4,4,5)).copy()
        q=temperature(p,[3]*4,(5,4,3))
        for a,l in enumerate((5,4,3)):
            np.testing.assert_allclose(q[:,a,:,:,:l].sum(2),1);self.assertTrue((np.diff(q[:,a,:,:,:l],axis=2)>0).all())
    def test_epoch_selection_pools_events_not_folds(self):
        # 第一轮=(1+90)/101，第二轮=(0+100)/101；不能平均两折NLL而选第二轮。
        a=[{'epoch':1,'nll_sum':[0,0,0,1],'event_count':[0,0,0,1]},{'epoch':2,'nll_sum':[0,0,0,0],'event_count':[0,0,0,1]}]
        b=[{'epoch':1,'nll_sum':[0,0,0,90],'event_count':[0,0,0,100]},{'epoch':2,'nll_sum':[0,0,0,100],'event_count':[0,0,0,100]}]
        self.assertEqual(select_epoch([a,b])['selected_epoch'],1)
    def test_conditional_nll_chain_rule(self):
        a=np.arange(1,13,dtype=float).reshape(4,3);q=a/a.sum();m=q.sum(0);p=q/m
        self.assertAlmostEqual(-np.log(q[2,1]),-np.log(m[1])-np.log(p[2,1]))

class ResumeTests(unittest.TestCase):
    def test_actual_training_interruption_resume_equals_uninterrupted(self):
        with tempfile.TemporaryDirectory() as f:
            ctx,s,cache=fixture(f);ex={'precision':'fp32','microbatch':2,'cuda_graph':False}
            fit=ctx.indices['train'];validation=np.arange(25,28)
            train_job(ctx,cache,ex,'T2_hourly',42,fit,validation,2,'full',SimpleNamespace(requested=False))
            with self.assertRaises(KeyboardInterrupt):
                train_job(ctx,cache,ex,'T2_hourly',42,fit,validation,2,'resumed',SimpleNamespace(requested=True))
            state=load_checkpoint(Path(f)/'models/resumed/last.pt');self.assertEqual(state['next_offset'],4)
            train_job(ctx,cache,ex,'T2_hourly',42,fit,validation,2,'resumed',SimpleNamespace(requested=False))
            a=load_checkpoint(Path(f)/'models/full/last.pt');b=load_checkpoint(Path(f)/'models/resumed/last.pt')
            for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
            for pa,pb in zip(a['optimizer']['state'].values(),b['optimizer']['state'].values()):
                for k in pa:torch.testing.assert_close(pa[k],pb[k],rtol=0,atol=0)
    def test_unique_checkpoint_versions_and_hash_rejection(self):
        with tempfile.TemporaryDirectory() as f:
            p=Path(f)/'last.pt';a=save_checkpoint(p,{'x':torch.tensor([1])});b=save_checkpoint(p,{'x':torch.tensor([2])})
            self.assertNotEqual(a,b);self.assertEqual(load_checkpoint(p)['x'].item(),2)
            b.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):load_checkpoint(p)
    def test_windows_permission_error_retries_without_deleting_target(self):
        with patch('stage10_time.checkpoint_io.os.replace',side_effect=[PermissionError(13,'locked'),None]) as replace,patch('stage10_time.checkpoint_io.time.sleep'):
            replace_retry('new','old');self.assertEqual(replace.call_count,2)
    def test_bare_cuda_sets_integer_zero(self):
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.set_device') as setdev,patch('torch.cuda.set_per_process_memory_fraction'):
            self.assertEqual(str(configure_device('cuda',.8)),'cuda:0');setdev.assert_called_once_with(0)

if __name__=='__main__':unittest.main()
