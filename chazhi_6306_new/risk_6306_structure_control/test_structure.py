"""Scientific and recovery tests on synthetic data; no real catalogue or GPU needed."""
import copy
import contextlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
import torch
from .synthetic import fixture
from ._vendor.data import prepare_stage,history_batch,sha,read_json
from ._vendor.model import fit_loss_stats,objective,ProjectionNet,project_field
from ._vendor.train import fit_run as original_fit
from .common import state_digest,completed,environment,separate_output,dump
from .models import build_pair,validate_predictions
from .metrics import consistency,conditional_time,score,pair_tables
from .train import fit,predict
from .baseline import check_run,reuse_issues,reproduce,find_baseline
from .run import execute


class StructureTests(unittest.TestCase):
    def setUp(self):
        # Keep temporary synthetic epoch logs out of the real-experiment console.
        self.synthetic_stdout=io.StringIO()
        self.redirect=contextlib.redirect_stdout(self.synthetic_stdout)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__,None,None,None)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.ctx=fixture(70); cls.train=np.arange(10,31); cls.ev=np.arange(42,51)
        cls.stage=prepare_stage(cls.ctx,cls.train,4,3)
        cls.stats=fit_loss_stats(cls.stage,cls.train)
        cls.settings=dict(epochs=2,hidden=2,batch_size=8,lr=.001,weight_decay=.0001,threads=2)
        cls.weights=[.1,.3]

    def test_backbone_initialization_matches_original_exactly(self):
        a,b=build_pair(self.stage,self.stats,self.settings,42)
        self.assertEqual(state_digest(a,True),state_digest(b,True))
        torch.manual_seed(42)
        old=ProjectionNet(self.stage['area'],3,4,self.stats['mean_daily_count'],2)
        self.assertEqual(state_digest(a),state_digest(old))
        self.assertNotEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))

    def test_independent_shapes_supports_and_day_time_rules(self):
        common,independent=build_pair(self.stage,self.stats,self.settings,42)
        for arm,model in [('common',common),('independent',independent)]:
            pred=predict(model,self.stage,self.ev,'cpu',3,arm)
            validate_predictions(pred,self.stage,self.ev,arm)
            for k in self.stage['labels']:
                self.assertTrue((pred[k][:,~self.stage['masks'][k]]==0).all())
        np.testing.assert_allclose(pred['day'],pred['xy'].sum((1,2)),rtol=5e-6,atol=1e-7)
        np.testing.assert_allclose(pred['time'],pred['tx'].sum(2),rtol=5e-6,atol=1e-7)
        self.assertGreater(max(r['relative_l1'] for r in consistency(pred,{})),1e-7)

    def test_common_all_28_equalities_hold_to_float_precision(self):
        common,_=build_pair(self.stage,self.stats,self.settings,42)
        p=predict(common,self.stage,self.ev,'cpu',3,'common'); rows=consistency(p,{})
        self.assertEqual(len(rows),28*len(self.ev))
        self.assertLess(max(r['relative_l1'] for r in rows),2e-6)

    def test_equal_totals_do_not_hide_wrong_shared_axis(self):
        f=torch.ones((1,2,2,2,3)); p={k:v.numpy() for k,v in project_field(f).items()}
        p['tx'][0,0,0]+=1; p['tx'][0,0,1]-=1
        rows=consistency(p,{})
        self.assertEqual(max(r['absolute_l1'] for r in rows if r['axis']=='total'),0)
        self.assertGreater(max(r['absolute_l1'] for r in rows if r['axis']=='x'),0)

    def test_every_independent_head_receives_supervision(self):
        _,model=build_pair(self.stage,self.stats,self.settings,42)
        ids=np.array([14,15]); x={k:torch.from_numpy(v) for k,v in history_batch(self.stage['views'],ids).items()}
        y={k:torch.from_numpy(v[ids]) for k,v in self.stage['labels'].items()}
        masks={k:torch.as_tensor(v) for k,v in self.stage['masks'].items()}
        loss,_=objective(model(x),y,masks,self.stats,*self.weights); loss.backward()
        for head in model.heads.values():
            self.assertTrue(torch.isfinite(head.weight.grad).all()); self.assertGreater(head.weight.grad.abs().sum(),0)
        self.assertGreater(model.encoders['xy'].gates.weight.grad.abs().sum(),0)

    def test_zero_head_weights_reproduce_same_uniform_prior(self):
        common,independent=build_pair(self.stage,self.stats,self.settings,42)
        for layer in (common.xy_out,common.xz_out,common.yz_out):
            torch.nn.init.zeros_(layer.weight); torch.nn.init.zeros_(layer.bias)
        for layer in independent.heads.values(): torch.nn.init.zeros_(layer.weight)
        a=predict(common,self.stage,self.ev,'cpu',3,'common')
        b=predict(independent,self.stage,self.ev,'cpu',3,'independent')
        for k in a: np.testing.assert_allclose(a[k],b[k],rtol=2e-6,atol=1e-8)

    def test_new_common_training_matches_original_recipe(self):
        settings={**self.settings,'epochs':1}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            old,cfg,_=original_fit(root/'old',self.stage,self.train,self.ev,42,self.weights,{},'cpu',settings)
            new,newcfg,_=fit(root/'new',self.stage,self.train,self.ev,42,self.weights,settings,'cpu','common',{})
            for k in old: np.testing.assert_array_equal(old[k],new[k])
            self.assertEqual(cfg['initial_state_sha256'],newcfg['initial_state_sha256'])

    def test_interrupted_resume_exact_and_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); args=(self.stage,self.train,self.ev,43,self.weights,self.settings,'cpu','independent',{})
            full,_,_=fit(root/'full',*args)
            with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_INTERRUPTION'):
                fit(root/'resume',*args,_stop_after_epoch=1)
            resumed,_,_=fit(root/'resume',*args)
            for k in full: np.testing.assert_array_equal(full[k],resumed[k])
            _,_,reuse=fit(root/'resume',*args); self.assertTrue(reuse)
            with (root/'resume'/'predictions.npz').open('ab') as f:f.write(b'TAMPER')
            with self.assertRaises(ValueError): fit(root/'resume',*args)

    def test_changed_settings_and_noncontiguous_resume_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'run'; args=(self.stage,self.train,self.ev,42,self.weights)
            fit(folder,*args,self.settings,'cpu','independent',{})
            with self.assertRaises(ValueError):fit(folder,*args,{**self.settings,'lr':.02},'cpu','independent',{})
            (folder/'completed.json').unlink(); (folder/'epochs'/'001'/'completed.json').unlink()
            with self.assertRaisesRegex(ValueError,'Noncontiguous'):fit(folder,*args,self.settings,'cpu','independent',{})

    def test_reuse_config_checkpoint_and_score_reproduction(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'six'; protocol={'settings':self.settings}
            pred,_,_=original_fit(folder,self.stage,self.train,self.ev,42,self.weights,protocol,'cpu',self.settings)
            cfg,_,_=check_run(folder,self.stage,self.train,self.ev,42,self.weights,protocol)
            task=dict(folder=folder,stage=self.stage,train=self.train,ev=self.ev,seed=42,period='A',common_cfg=cfg)
            p,errors=reproduce(task,'cpu',self.settings)
            for k in pred:np.testing.assert_array_equal(p[k],pred[k])
            self.assertEqual(max(errors.values()),0)
            self.assertEqual(reuse_issues([task],'cpu'),[])
            self.assertTrue(reuse_issues([task],'cuda'))
            with self.assertRaises(ValueError):check_run(folder,self.stage,self.train,self.ev,42,[1.,1.],protocol)

    def test_conditional_time_score_and_all_heads_reported(self):
        counts=np.array([[0,2,0,0],[0,0,0,0]])
        self.assertAlmostEqual(conditional_time(counts,np.ones((2,4)))['conditional_time_event_nll'],np.log(4))
        p=predict(build_pair(self.stage,self.stats,self.settings,42)[1],self.stage,self.ev,'cpu',3,'independent')
        scored=score(p,self.stage,self.ev,self.ctx,'A',42,'independent',self.stats,self.weights)
        self.assertEqual([r['source_view'] for r in scored[5]],['tx','ty','tz'])
        self.assertEqual([r['primary_time_source'] for r in scored[5]],[True,False,False])

    def test_protected_inputs_and_ambiguous_baselines(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(ValueError):separate_output(root/'data'/'new',root/'b',root/'s',root)
            with self.assertRaises(ValueError):separate_output(root,root/'b',root/'s',root)
            for name in ('session_a','session_b'):
                dump(root/'output_6306_projection_supervision_v1'/name/'completed.json',
                     dict(status='projection_supervision_experiment_complete'))
            with self.assertRaisesRegex(ValueError,'Multiple'):find_baseline(root)

    def test_full_synthetic_six_pair_pipeline_and_idempotence(self):
        # Short budget only inside this test. Real entrypoint enforces original 15 epochs.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); baseline=root/'baseline'; out=root/'result'
            settings={**self.settings,'epochs':1}; protocol=dict(settings=settings,seeds=[42,43,44],implementation={})
            tasks=[]; fingerprints={}; audits=[]
            for period in ('A','B'):
                ev=self.ev if period=='A' else np.arange(56,65)
                for seed in (42,43,44):
                    folder=baseline/'models'/f'{period}_six_seed{seed}'
                    original_fit(folder,self.stage,self.train,ev,seed,self.weights,protocol,'cpu',settings)
                    cfg,_,_=check_run(folder,self.stage,self.train,ev,seed,self.weights,protocol)
                    tasks.append(dict(period=period,seed=seed,folder=folder,stage=self.stage,
                                      train=self.train,ev=ev,weights=self.weights,common_cfg=cfg))
                    fingerprints[str(folder/'completed.json')]=sha(folder/'completed.json')
                    audits.append(dict(period=period,seed=seed))
            execute(self.ctx,protocol,tasks,baseline,out,fingerprints,audits,'run','cpu','reuse')
            self.assertTrue(completed(out)); summary=read_json(out/'SUMMARY.json')
            self.assertEqual(summary['training_this_invocation']['new_fits'],6)
            import pandas as pd
            metrics=pd.read_csv(out/'metrics.csv')
            self.assertEqual(len(metrics),12); self.assertEqual(len(pd.read_csv(out/'time_head_metrics.csv')),36)
            with zipfile.ZipFile(out/'structure_results.zip') as z:
                self.assertIn('REPORT.md',z.namelist())
                self.assertFalse(any(n.endswith(('.npz','.pth')) for n in z.namelist()))
            digest=sha(out/'completed.json')
            execute(self.ctx,protocol,tasks,baseline,out,fingerprints,audits,'run','cpu','reuse')
            self.assertEqual(digest,sha(out/'completed.json'))

    def test_real_source_schema_and_windows_path_relocation(self):
        from .synthetic import write_source
        from .common import HERE
        from ._vendor.data import select_period
        from .baseline import load_context
        with tempfile.TemporaryDirectory() as d:
            project=Path(d); ctx=write_source(project)
            baseline=project/'output_6306_projection_supervision_v1'/'session_synthetic'
            settings={**self.settings,'epochs':15,'batch_size':64}
            windows='E:/bye/code/chazhi_6306_new'
            protocol=dict(history_days=10,threshold_J=1e5,seeds=[42,43,44],settings=settings,
                future_time_bins=4,z_bins=3,implementation=read_json(HERE/'source_manifest.json')['original_files'],
                source_run=windows+'/output_6306_rotated_v1/session_synthetic',
                source_hashes={k.replace(str(project),windows).replace('/','\\'):v for k,v in ctx['fingerprints'].items()})
            dump(baseline/'protocol.json',protocol)
            selected={p:dict(spatial=.1,temporal=.3) for p in ('A','B')}; dump(baseline/'selected_weights.json',selected)
            names=['protocol.json','selected_weights.json']
            for period in ('A','B'):
                train,ev=select_period(ctx['samples'],period); stage=prepare_stage(ctx,train,4,3)
                audit=f'prepared/{period}_final/audit.json'; dump(baseline/audit,stage['audit']); names.append(audit)
                for seed in (42,43,44):
                    folder=baseline/'models'/f'{period}_six_seed{seed}'
                    original_fit(folder,stage,train,ev,seed,self.weights,protocol,'cpu',settings)
                    names.append((folder/'completed.json').relative_to(baseline).as_posix())
            dump(baseline/'completed.json',dict(status='projection_supervision_experiment_complete',
                                              hashes={n:sha(baseline/n) for n in names}))
            loaded,p,tasks,fingerprints,rows=load_context(project,baseline)
            self.assertEqual(len(tasks),6); self.assertEqual(len(rows),6)
            self.assertEqual(p['settings']['epochs'],15)
            self.assertEqual(loaded['fingerprints'],ctx['fingerprints'])
            self.assertGreater(len(fingerprints),25)


if __name__=='__main__': unittest.main()
