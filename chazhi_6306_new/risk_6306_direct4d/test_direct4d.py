"""Scientific and end-to-end synthetic checks; never fits the real catalogue."""
import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ._snapshot._legacy.synthetic import fixture
from ._snapshot._legacy._vendor.data import prepare_stage, history_batch, time_bins
from ._snapshot._legacy._vendor.model import fit_loss_stats, project_field
from ._snapshot._legacy.common import state_digest, environment, dump, read_json, sha, finish, completed
from ._snapshot.train import fit as original_fit
from ._snapshot.features import build_aux, attach
from ._snapshot.mining_source import clean_reports
from .joint import JointCounts, make_joint_counts, fit_joint_stats, joint_objective, evaluate_field, summarize_joint
from .train import fit, build_model, load_model, predict
from .context import check_engineering, reproduce, resolve_baseline, source_key
from .common import safe_output, exclusive
from .report import contrasts, DIRECTIONS
from .run import execute


def make_aux(ctx):
    dates = pd.to_datetime(ctx['arr']['dates']) - pd.Timedelta(days=1)
    raw = pd.DataFrame([dict(source_row=i+2, date_raw=d.strftime('%y%m%d'), advance_m=1.,
                            cumulative_m=20.+i, remaining_m=1000.-20.-i, production_opinion='正常生产')
                        for i, d in enumerate(dates)])
    clean, audit = clean_reports(raw); aux, lineage = build_aux(clean, ctx['arr'])
    return aux, lineage, clean, audit, dict(synthetic_only=True)


class Direct4DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.ctx = fixture(75); cls.train = np.arange(10, 32, 3); cls.ev = np.arange(42, 51)
        cls.stage = prepare_stage(cls.ctx, cls.train, 4, 3)
        cls.aux_info = make_aux(cls.ctx); cls.aug = attach(cls.stage, cls.aux_info[0], cls.train)
        cls.joint = make_joint_counts(cls.ctx, cls.stage)
        cls.settings = dict(epochs=2, hidden=2, batch_size=4, lr=.001, weight_decay=.0001, threads=2)
        cls.weights = [.1, .3]

    def setUp(self):
        capture = contextlib.redirect_stdout(io.StringIO()); capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def task(self, mode='engineering', seed=42, period='A'):
        stage = self.aug if mode == 'engineering' else self.stage
        model = build_model(stage, self.settings, seed, self.train, mode)
        return dict(period=period, seed=seed, stage=stage, joint=self.joint, train=self.train.copy(), ev=self.ev.copy(),
                    weights=self.weights, initial_state_sha256=state_digest(model))

    def test_all_six_joint_marginals_match_original_labels(self):
        field = torch.from_numpy(self.joint.batch(np.arange(self.joint.days)))
        for name, array in self.stage['labels'].items():
            np.testing.assert_array_equal(project_field(field)[name], array)

    def test_repeated_events_stay_counts_and_sparse_batch_order(self):
        joint = JointCounts(4, (2, 2, 2, 2), [[1, 0, 1, 1, 0], [3, 1, 0, 0, 1]], [3, 1], np.ones((2, 2), bool))
        x = joint.batch([3, 0, 1]); self.assertEqual(x[2, 0, 1, 1, 0], 3)
        np.testing.assert_array_equal(x.sum((1,2,3,4)), [1, 0, 3])
        with self.assertRaises(ValueError): joint.batch([1,1])

    def test_time_boundaries_and_timezone(self):
        e = pd.DataFrame(dict(date=['2023-01-01']*5,
             datetime=['2023-01-01T00:00:00+08:00','2023-01-01T05:59:59+08:00',
                       '2023-01-01T06:00:00+08:00','2023-01-01T12:00:00+08:00','2023-01-01T23:59:59+08:00']))
        np.testing.assert_array_equal(time_bins(e,4), [0,0,1,2,3])
        with self.assertRaises(ValueError): time_bins(e.assign(datetime=e.datetime.str[:-6]),4)

    def test_half_deviance_gradient_and_invalid_cells(self):
        r = torch.tensor([[[[[.3, 99.], [.7, 88.]]]]], dtype=torch.float64, requires_grad=True)
        n = torch.tensor([[[[[2., 0.], [0., 0.]]]]], dtype=torch.float64)
        active = torch.tensor([[True,False],[True,False]])
        loss, _ = joint_objective(r,n,active,dict(normalizer=1.,epsilon=1e-12))
        expected = .3+.7-2+2*np.log(2/.3)
        self.assertAlmostEqual(loss.item(), expected, places=12); loss.backward()
        np.testing.assert_allclose(r.grad.numpy().ravel(), [1-2/.3,0,1,0])

    def test_zero_event_days_contribute_and_loss_is_finite(self):
        r = torch.full((2,4,3,2,2), .01, requires_grad=True); n = torch.zeros_like(r)
        loss,_ = joint_objective(r,n,torch.ones((2,2),dtype=torch.bool),dict(normalizer=1.,epsilon=1e-12))
        self.assertAlmostEqual(loss.item(), .48, places=6); loss.backward()
        self.assertTrue(torch.all(r.grad > 0))
        n[0,0,0,0,0] = 1
        tiny,_ = joint_objective(torch.zeros_like(r),n,torch.ones((2,2),dtype=torch.bool),dict(normalizer=1.,epsilon=1e-12))
        self.assertTrue(torch.isfinite(tiny))

    def test_joint_loss_distinguishes_same_six_pairwise_marginals(self):
        index = np.indices((2,2,2,2)).sum(0)
        even, odd = (index%2==0).astype(np.float64), (index%2==1).astype(np.float64)
        a, b = torch.from_numpy(even[None]+.1), torch.from_numpy(odd[None]+.1)
        for k in ('xy','xz','yz','tx','ty','tz'): torch.testing.assert_close(project_field(a)[k],project_field(b)[k])
        target=torch.from_numpy(even[None]); mask=torch.ones((2,2),dtype=torch.bool); stats=dict(normalizer=1.,epsilon=1e-12)
        self.assertLess(joint_objective(a,target,mask,stats)[0],joint_objective(b,target,mask,stats)[0])

    def test_normalizer_uses_only_training_targets_and_batch_reduction(self):
        before=fit_joint_stats(self.joint,self.train,self.stage['area'])
        counts=self.joint.counts.copy(); counts[self.joint.coordinates[:,0]>self.train.max()] *= 100
        changed=JointCounts(self.joint.days,self.joint.shape,self.joint.coordinates,counts,self.joint.active)
        self.assertEqual(before,fit_joint_stats(changed,self.train,self.stage['area']))
        y=torch.from_numpy(self.joint.batch(self.train)); r=torch.full_like(y,.001)
        mask=torch.from_numpy(self.joint.active)
        whole=joint_objective(r,y,mask,before)[0]
        parts=sum(joint_objective(r[i:i+1],y[i:i+1],mask,before)[0] for i in range(len(r)))/len(r)
        torch.testing.assert_close(whole,parts)

    def test_poisson_nll_includes_factorial_and_zero_days(self):
        stage=dict(masks={'xy':np.ones((1,1),bool)},bins=2,z_bins=1)
        r=np.array([[[[[.2]]],[[[.3]]]],[[[[.4]]],[[[.1]]]]])
        n=np.zeros_like(r); n[0,0,0,0,0]=2
        daily,events=evaluate_field(r,n,stage,[0,1],['d0','d1'],{})
        self.assertAlmostEqual(daily[0]['poisson_nll'],.5-2*np.log(.2)+np.log(2))
        self.assertAlmostEqual(daily[1]['poisson_nll'],.5)
        self.assertEqual(events[0]['events'],2)
        result=summarize_joint(daily); self.assertEqual(result['observed_total_count'],2)

    def test_gradients_reach_common_and_engineering_layers(self):
        task=self.task(); model=build_model(self.aug,self.settings,42,self.train,'engineering')
        x={k:torch.from_numpy(v) for k,v in history_batch(self.aug['views'],self.train).items()}
        y=torch.from_numpy(self.joint.batch(self.train)); stats=fit_joint_stats(self.joint,self.train,self.stage['area'])
        opt=torch.optim.AdamW(model.parameters(),lr=.01)
        for step in range(2):
            opt.zero_grad(); loss,_=joint_objective(model(x,return_field=True)['field'],y,torch.from_numpy(self.joint.active),stats)
            loss.backward()
            self.assertGreater(model.engineering.out.weight.grad.abs().sum().item(),0)
            for name in ('xy_out','xz_out','yz_out'): self.assertGreater(getattr(model.base,name).weight.grad.abs().sum().item(),0)
            if step: self.assertGreater(model.engineering.gates.weight.grad.abs().sum().item(),0)
            opt.step()

    def test_projection_arm_reproduces_existing_training_both_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for mode in ('micro','engineering'):
                task=self.task(mode)
                original_fit(root/(mode+'_old'),task['stage'],self.train,self.ev,42,self.weights,
                             self.settings,'cpu','common',{},mode=mode,defer_prediction=True)
                fit(root/(mode+'_new'),task,self.settings,'cpu','projection',mode,{})
                a=torch.load(root/(mode+'_old')/'last_model.pth',weights_only=True)
                b=torch.load(root/(mode+'_new')/'last_model.pth',weights_only=True)
                for key in a['model']: torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)

    def test_resume_exact_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); task=self.task(seed=43)
            fit(root/'full',task,self.settings,'cpu','direct4d','engineering',{})
            with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_INTERRUPTION'):
                fit(root/'resume',task,self.settings,'cpu','direct4d','engineering',{},_stop_after_epoch=1)
            cfg,_=fit(root/'resume',task,self.settings,'cpu','direct4d','engineering',{})
            a=torch.load(root/'full'/'last_model.pth',weights_only=True)
            b=torch.load(root/'resume'/'last_model.pth',weights_only=True)
            for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
            self.assertTrue(fit(root/'resume',task,self.settings,'cpu','direct4d','engineering',{})[1])
            with self.assertRaises(ValueError):fit(root/'resume',task,{**self.settings,'lr':.02},'cpu','direct4d','engineering',{})
            with (root/'resume'/'last_model.pth').open('ab') as f:f.write(b'tamper')
            with self.assertRaises(ValueError):fit(root/'resume',task,self.settings,'cpu','direct4d','engineering',{})

    def test_same_seed_batch_order_across_supervision(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.task('micro');root=Path(d)
            for arm in ('projection','direct4d'):fit(root/arm,task,self.settings,'cpu',arm,'micro',{})
            a=pd.read_csv(root/'projection'/'loss_log.csv');b=pd.read_csv(root/'direct4d'/'loss_log.csv')
            np.testing.assert_array_equal(a.batch_order_sha256,b.batch_order_sha256)

    def test_missing_event_metrics_and_paired_arithmetic(self):
        rows=[dict(period='A',seed=42,arm=arm,**{m:v for m in DIRECTIONS}) for arm,v in [('projection',1.),('direct4d',2.)]]
        p,s=contrasts(rows)
        self.assertEqual(p.loc[p.metric=='cell_AP','signed_advantage'].iloc[0],1.)
        self.assertEqual(p.loc[p.metric=='joint_poisson_nll_per_day','signed_advantage'].iloc[0],-1.)
        with self.assertRaises(ValueError):contrasts(rows[:-1])
        for row in rows:
            for metric in DIRECTIONS:row[metric]=None
        p,s=contrasts(rows);self.assertTrue(p.signed_advantage.isna().all());self.assertTrue((s.seeds==0).all())

    def test_lock_and_protected_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(ValueError):safe_output(root/'data'/'out',root,[])
            with exclusive(root/'out'):
                with self.assertRaises(ValueError):
                    with exclusive(root/'out'):pass
            with exclusive(root/'out'):pass

    def test_source_identity_rebases_only_known_locations(self):
        self.assertEqual(source_key('E:/old/output_6306_rotated_v1/session_old/prepared_dataset.npz'),
                         source_key('/new/output_6306_rotated_v1/session_new/prepared_dataset.npz'))
        self.assertEqual(source_key('E:/old/data/6306_all.csv'), 'data/6306_all.csv')
        with self.assertRaises(ValueError):source_key('/arbitrary/prepared_dataset.npz')

    def test_complete_reuse_pipeline_and_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); old=root/'old'; old.mkdir(); tasks=[]
            old_spec=dict(synthetic_only=True);dump(old/'protocol.json',old_spec)
            (old/'predictions').mkdir()
            for period in ('A','B'):
                for seed in (42,43,44):
                    task=self.task(seed=seed,period=period)
                    if period=='B':task['ev']=np.arange(56,65)
                    folder=old/'models'/f'{period}_common_engineering_seed{seed}'
                    pred,cfg,_=original_fit(folder,self.aug,self.train,task['ev'],seed,self.weights,self.settings,
                                          'cpu','common',dict(period=period,spec=old_spec))
                    np.savez_compressed(old/'predictions'/f'{period}_common_engineering_seed{seed}.npz',**pred)
                    tasks.append(task)
            finish(old);root_end=read_json(old/'completed.json');hashes={}
            for t in tasks:check_engineering(old,t,self.settings,old_spec,root_end,hashes,'cpu',True)
            with self.assertRaisesRegex(ValueError,'runtime differs'):
                check_engineering(old,tasks[0],self.settings,old_spec,root_end,{},'cuda',True)
            protocol=dict(settings=self.settings,seeds=[42,43,44])
            execute(self.ctx,protocol,tasks,hashes,self.aux_info,root/'result','run','cpu','reuse','engineering')
            out=root/'result';self.assertTrue(completed(out))
            self.assertEqual(len(pd.read_csv(out/'metrics.csv')),12)
            s=read_json(out/'SUMMARY.json');self.assertEqual(s['execution_counts_this_invocation']['new_fits'],6)
            self.assertEqual(s['execution_counts_this_invocation']['old_comparators_reused'],6)
            with zipfile.ZipFile(out/'direct4d_results.zip') as z:
                self.assertIn('joint_daily_scores.csv',z.namelist())
                self.assertFalse(any(n.endswith(('.pth','.npz')) for n in z.namelist()))
                for name,h in json.loads(z.read('ARCHIVE_MANIFEST.json')).items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),h)
            digest=sha(out/'completed.json')
            execute(self.ctx,protocol,tasks,hashes,self.aux_info,out,'run','cpu','reuse','engineering')
            self.assertEqual(digest,sha(out/'completed.json'))
            # Same cache/model shapes do not allow altered dates or altered predictions.
            t=tasks[0];saved=t['old_prediction']
            with np.load(saved) as z:bad={k:z[k].copy() for k in z.files}
            bad['xy']*=2;np.savez_compressed(root/'bad.npz',**bad)
            with self.assertRaises(AssertionError):reproduce({**t,'old_prediction':root/'bad.npz'},self.settings,'engineering','cpu')


if __name__=='__main__':unittest.main()
