import tempfile
from pathlib import Path
import unittest
import zipfile
import numpy as np
import pandas as pd
import torch
from ..features import prepare_intraday,raw_projections,attach,KEYS
from ..models import build
from ..training import train,predict
from .._compat.adapter import infer,dump,sha
from .._compat.evaluate import evaluate_task
from .._compat._frozen._snapshot._legacy.synthetic import fixture
from .._compat._frozen._snapshot._legacy._vendor.data import prepare_stage,history_batch,time_bins
from .._compat._frozen._snapshot._legacy._vendor.model import project_field
from .._compat._frozen.joint import make_joint_counts
from .._compat._frozen.train import build_model
from .._compat._frozen.common import state_digest,completed,safe_output
from ..report import aggregate,extra_outputs,input_preview,archive


class IntradayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ctx=fixture(90);cls.ids=np.arange(10,50)
        cls.settings=dict(hidden=2,threads=1,batch_size=8,epochs=2,lr=.001,weight_decay=.0001)
        cls.stage=prepare_stage(cls.ctx,cls.ids,4,3)
        ny,nx=cls.stage['area'].shape
        cls.stage['views']['aux']=np.zeros((90,7,ny,nx),np.float32)
        cls.joint=make_joint_counts(cls.ctx,cls.stage)
        cls.extras,cls.audit=prepare_intraday(cls.ctx,cls.stage,cls.ids)

    def task(self,period='A',seed=42):
        task=dict(period=period,seed=seed,stage=self.stage,joint=self.joint,train=self.ids,
                  ev=np.arange(56,60) if period=='A' else np.arange(63,67),weights=[.3,.3])
        base=build_model(self.stage,self.settings,seed,self.ids,'engineering')
        task['initial_state_sha256']=state_digest(base)
        return task

    def batch(self,arm,ids=None):
        stage=attach(self.stage,self.extras[arm])
        return {k:torch.from_numpy(v) for k,v in history_batch(stage['views'],self.ids[:2] if ids is None else ids).items()}

    def test_clock_bins_include_boundaries_and_timezone(self):
        e=pd.DataFrame(dict(date=['2023-01-01']*5,datetime=['2023-01-01T00:00:00+08:00','2023-01-01T06:00:00+08:00',
            '2023-01-01T12:00:00+08:00','2023-01-01T18:00:00+08:00','2023-01-01T23:59:59+08:00']))
        np.testing.assert_array_equal(time_bins(e,4),[0,1,2,3,3])
        e.loc[0,'datetime']='2023-01-01T00:00:00'
        with self.assertRaises(ValueError):time_bins(e,4)

    def test_raw_clock_projections_conserve_count_and_energy(self):
        raw,_=raw_projections(self.ctx,self.stage)
        edges=dict(tx=self.ctx['arr']['x_edges'],ty=self.ctx['arr']['y_edges'],tz=self.stage['audit']['z_edges'])
        expected=np.zeros((90,3));ev=self.ctx['events']
        for row in ev.itertuples():
            expected[row.day_index,0]+=1
            expected[row.day_index,2 if row.energy_J>=1e5 else 1]+=row.energy_J
        for key,a in raw.items():
            reconstructed=(a*np.diff(edges[key])[None,None,None,:]*6/10000).sum((2,3))
            np.testing.assert_allclose(reconstructed,expected,rtol=1e-7,atol=1e-8)

    def test_flat_control_is_raw_mean_not_mean_of_log(self):
        raw,_=raw_projections(self.ctx,self.stage)
        for key in KEYS:
            scale=np.array(self.audit['scales'][key])
            expected=np.repeat(np.log1p(raw[key].mean(2,keepdims=True))/scale[None,:,None,None],4,axis=2)
            np.testing.assert_allclose(self.extras['clock_flat'][key],expected,rtol=1e-6,atol=1e-7)
            for t in range(1,4):np.testing.assert_array_equal(self.extras['clock_flat'][key][:,:,0],self.extras['clock_flat'][key][:,:,t])

    def test_same_spatial_history_different_clock_is_distinguished(self):
        changed={**self.ctx,'events':self.ctx['events'].copy()}
        dt=pd.to_datetime(changed['events'].datetime)
        hour=(dt.dt.hour+6)%24
        changed['events']['datetime']=[f'{date}T{h:02d}:00:00+08:00' for date,h in zip(changed['events'].date,hour)]
        extra,audit=prepare_intraday(changed,self.stage,self.ids)
        for k in KEYS:
            self.assertFalse(np.array_equal(extra['intraday'][k],self.extras['intraday'][k]))
            np.testing.assert_array_equal(extra['clock_flat'][k],self.extras['clock_flat'][k])
        self.assertEqual(audit['scales'],self.audit['scales'])

    def test_target_and_future_events_cannot_change_target_input(self):
        day=56;changed={**self.ctx,'events':self.ctx['events'].copy()}
        select=changed['events'].day_index>=day
        changed['events'].loc[select,'energy_J']*=100
        changed['events'].loc[select,'datetime']=[f'{x}T23:59:59+08:00' for x in changed['events'].loc[select,'date']]
        other,audit=prepare_intraday(changed,self.stage,self.ids)
        self.assertEqual(audit['scales'],self.audit['scales'])
        self.assertLess(max(audit['fit_history_ids']),int(self.ids.max()))
        for arm in ('intraday','clock_flat'):
            a=history_batch(other[arm],[day]);b=history_batch(self.extras[arm],[day])
            for k in KEYS:np.testing.assert_array_equal(a[k],b[k])

    def test_initial_network_matches_base_and_pair_exactly(self):
        t=self.task();a=build(t,self.settings);b=build(t,self.settings)
        self.assertEqual(state_digest(a),state_digest(b))
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
        with torch.no_grad():
            base=a.base(self.batch('intraday'),return_field=True)
            real=a(self.batch('intraday'),return_field=True)
            flat=b(self.batch('clock_flat'),return_field=True)
            for k in base:
                torch.testing.assert_close(base[k],real[k],rtol=0,atol=0)
                torch.testing.assert_close(real[k],flat[k],rtol=0,atol=0)

    def test_six_projections_remain_exact_marginals(self):
        model=build(self.task(),self.settings)
        with torch.no_grad():
            for head in model.clock_heads.values():head.weight.fill_(.1)
            out=model(self.batch('intraday'),return_field=True)
        self.assertTrue(torch.isfinite(out['field']).all())
        for k,v in project_field(out['field']).items():torch.testing.assert_close(out[k],v,rtol=0,atol=0)
        self.assertEqual(tuple(out['field'].shape),(2,*self.joint.shape))

    def test_new_branch_can_learn_and_respond_to_clock(self):
        model=build(self.task(),self.settings);opt=torch.optim.AdamW(model.parameters(),lr=.01)
        for _ in range(2):
            opt.zero_grad();out=model(self.batch('intraday'),return_field=True)
            (-torch.log(out['time'][:,0]+1e-9).mean()).backward();opt.step()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.clock_encoders.parameters() if p.grad is not None),0)
        with torch.no_grad():a=model(self.batch('intraday'))['time'];b=model(self.batch('clock_flat'))['time']
        self.assertGreater(float((a-b).abs().max()),0)

    def test_epoch_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);task=self.task();stage=attach(self.stage,self.extras['intraday'])
            train(root/'full',task,stage,self.settings,'cpu','intraday',{'synthetic':True})
            with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_INTERRUPTION'):
                train(root/'resume',task,stage,self.settings,'cpu','intraday',{'synthetic':True},stop_after_epoch=1)
            train(root/'resume',task,stage,self.settings,'cpu','intraday',{'synthetic':True})
            a=torch.load(root/'full/last_model.pth',weights_only=True);b=torch.load(root/'resume/last_model.pth',weights_only=True)
            self.assertEqual(a['config'],b['config'])
            for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
            train(root/'resume',task,stage,self.settings,'cpu','intraday',{'synthetic':True})
            with self.assertRaises(ValueError):train(root/'resume',task,stage,self.settings,'cpu','intraday',{'synthetic':False})

    def test_resume_after_final_epoch_and_corrupt_cache_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);task=self.task();stage=attach(self.stage,self.extras['clock_flat'])
            with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_INTERRUPTION'):
                train(root/'model',task,stage,self.settings,'cpu','clock_flat',{},stop_after_epoch=2)
            train(root/'model',task,stage,self.settings,'cpu','clock_flat',{})
            self.assertTrue(completed(root/'model'))
            a=predict(root/'model/last_model.pth',task,stage,self.settings,'cpu',root/'pred.npy')
            b=predict(root/'model/last_model.pth',task,stage,self.settings,'cpu',root/'pred.npy')
            np.testing.assert_array_equal(a,b);del a,b
            dump(root/'pred.json',{'identity':{},'field_sha256':'bad'})
            with self.assertRaises(ValueError):predict(root/'model/last_model.pth',task,stage,self.settings,'cpu',root/'pred.npy')

    def test_output_protects_source(self):
        with self.assertRaises(ValueError):safe_output(Path('/project/data/result'),Path('/project'),[])
        with self.assertRaises(ValueError):safe_output(Path('/project/output_old'),Path('/project'),[Path('/project/output_old')])

    def test_real_entrypoint_audit_does_not_train_or_infer(self):
        from unittest.mock import patch
        from ..run import main
        fixed=dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4)
        tasks=[self.task(period,seed) for period in ('A','B') for seed in (42,43,44)]
        with tempfile.TemporaryDirectory() as temp:
            with patch('risk_6306_intraday._compat.adapter.load',return_value=(self.ctx,{'settings':fixed},tasks,{})), \
                 patch('risk_6306_intraday._compat.adapter.infer') as inference, \
                 patch('risk_6306_intraday.training.train') as training:
                main(['audit','--project',temp,'--device','cpu'])
                inference.assert_not_called();training.assert_not_called()
            root=Path(temp)/'output_6306_intraday_v1/session_main'
            self.assertTrue((root/'audit.json').is_file())
            self.assertTrue((root/'input_audit_A.json').is_file())
            self.assertFalse((root/'models').exists())
        torch.set_num_threads(1)

    def test_complete_synthetic_reporting_and_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            for period in ('A','B'):
                for seed in (42,43,44):
                    task=self.task(period,seed);folder=out/'tasks'/f'{period}_seed{seed}';folder.mkdir(parents=True)
                    base=build_model(self.stage,self.settings,seed,self.ids,'engineering');base.eval()
                    with torch.no_grad():
                        x={k:torch.from_numpy(v) for k,v in history_batch(self.stage['views'],task['ev']).items()}
                        pred=base(x,return_field=True)
                    field=pred.pop('field').numpy();cache={k:v.numpy() for k,v in pred.items()};cache['ids']=task['ev']
                    torch.save({'model':base.state_dict()},folder/'base.pth');np.savez_compressed(folder/'base.npz',**cache)
                    task['checkpoints']={'projection':folder/'base.pth'};task['caches']={'projection':folder/'base.npz'}
                    original,errors=infer(task,'projection',self.settings,'cpu',out/'field_cache'/f'{period}{seed}.npy')
                    self.assertEqual(max(errors.values()),0)
                    fields={'spatial':original}
                    for arm in ('clock_flat','intraday'):
                        stage=attach(self.stage,self.extras[arm]);model=build(task,self.settings)
                        checkpoint=folder/(arm+'.pth');torch.save({'model':model.state_dict()},checkpoint)
                        fields[arm]=predict(checkpoint,task,stage,self.settings,'cpu',out/'field_cache'/f'{period}{seed}{arm}.npy')
                    evaluate_task(self.ctx,task,fields,folder);extra_outputs(self.ctx,task,fields,folder)
                    del fields,original
            dump(out/'audit.json',{'synthetic':True})
            input_preview(self.task(),self.extras,out/'input_preview_A.png')
            aggregate(out,repeats=30);archive(out)
            m=pd.read_csv(out/'metrics.csv');self.assertEqual(len(m),126)
            self.assertTrue((m.events==1).all())
            details=pd.read_csv(out/'event_details.csv');self.assertEqual(details.event_id.nunique(),2)
            probs=pd.read_csv(out/'time_probabilities.csv');s=probs.groupby(['period','seed','arm','date']).conditional_probability.sum()
            np.testing.assert_allclose(s,1,rtol=1e-7)
            self.assertEqual(len(list(out.glob('tasks/*/event_cases/*.png'))),4)
            with zipfile.ZipFile(out/'intraday_results.zip') as z:
                self.assertIn('metrics.csv',z.namelist());self.assertIn('RESULT_MANIFEST.json',z.namelist())
                self.assertFalse(any('field_cache' in n or n.endswith(('.pth','.npz','.npy')) for n in z.namelist()))


if __name__=='__main__':unittest.main()
