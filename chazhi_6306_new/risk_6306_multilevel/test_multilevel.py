"""Scientific invariants, exact high-task regression, resume, and complete pipeline."""
from pathlib import Path
import contextlib
import io
import json
import tempfile
import unittest
import zipfile
import numpy as np
import pandas as pd
import torch
from .synthetic import make_context,TEST_SETTINGS
from .model import build,initialization,loss_function,BANDS
from .metrics import grade_probabilities,high_plus_prior,classification,training_prior
from .data import grade_from_counts,unit_counts
from .train import fit,predict_saved,batch_inputs
from .run import execute,lock,safe_output
from ._engineer.train import fit as original_fit
from ._engineer._legacy._vendor.model import objective
from ._eval.core import read_json,sha,energy_level


class MultiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.ctx=make_context();cls.stage=cls.ctx['stages']['A']
        cls.stats=cls.ctx['stats']['A'];cls.train,cls.ev=cls.ctx['ec']['periods']['A'];cls.weights=cls.ctx['weights']['A']

    def setUp(self):
        self.quiet=contextlib.redirect_stdout(io.StringIO());self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__,None,None,None)

    def test_boundaries_and_maximum_not_energy_sum(self):
        np.testing.assert_array_equal(energy_level([999,1000,9999,10000,99999,100000]),[0,1,1,2,2,3])
        counts=np.array([[100,0,0],[5,1,0],[0,0,1],[0,0,0]])
        np.testing.assert_array_equal(grade_from_counts(counts),[1,2,3,0])

    def test_grade_probability_partition_and_nested_exceedance(self):
        rates=np.random.default_rng(2).random((5,3,8))*5;p=grade_probabilities(rates)
        np.testing.assert_allclose(p.sum(-1),1.)
        np.testing.assert_allclose(p[...,3],-np.expm1(-rates[:,2]))
        np.testing.assert_allclose(p[...,2:].sum(-1),-np.expm1(-rates[:,1:].sum(1)))
        np.testing.assert_allclose(p[...,1:].sum(-1),-np.expm1(-rates.sum(1)))
        np.testing.assert_array_equal(grade_probabilities(np.zeros((1,3))),[[1,0,0,0]])
        self.assertTrue(np.isfinite(grade_probabilities(np.full((1,3),1e6))).all())

    def test_aggregate_rates_before_day_probability(self):
        r=np.array([[[1.,1.],[0,0],[0,0]]]);cells=grade_probabilities(r)
        day=grade_probabilities(r.sum(2))
        self.assertAlmostEqual(day[0,0],cells[0,:,0].prod())
        self.assertNotAlmostEqual(day[0,1],cells[0,:,1].max())

    def test_high_prior_decoder_uses_training_proportions(self):
        prior=training_prior([0,0,1,2,3]);p=high_plus_prior(np.array([0.,1.]),prior)
        np.testing.assert_allclose(p[0],[.5,.25,.25,0])
        self.assertAlmostEqual(p[1,3],1-np.exp(-1));np.testing.assert_allclose(p.sum(1),1)

    def test_classification_absent_classes_and_confusion(self):
        p=np.eye(4)[[0,0,2,3]];y=[0,1,2,3]
        row,pc,cm,pred=classification(y,p)
        self.assertEqual(row['accuracy'],.75);self.assertEqual(cm[1,0],1)
        self.assertAlmostEqual(row['macro_F1_4'],(2/3+0+1+1)/4)
        row,pc,_,_=classification([0,0],np.array([[1,0,0,0]]*2))
        self.assertEqual(row['macro_F1_4'],.25);self.assertIsNone(pc[3]['recall'])

    def test_same_initial_shared_high_and_forward_output(self):
        high=build(self.stage,self.stats,TEST_SETTINGS,42,'high_only')
        multi=build(self.stage,self.stats,TEST_SETTINGS,42,'multilevel')
        self.assertEqual(initialization(high)['shared_and_high_initial_sha256'],initialization(multi)['shared_and_high_initial_sha256'])
        x=batch_inputs(self.stage,self.ev[:2],'cpu')
        a=high(x)['band3'];b=multi(x)['band3']
        for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
        self.assertGreater(initialization(multi)['parameters'],initialization(high)['parameters'])

    def test_six_projections_and_all_band_gradients(self):
        model=build(self.stage,self.stats,TEST_SETTINGS,43,'multilevel');ids=self.train
        masks={k:torch.from_numpy(v) for k,v in self.stage['masks'].items()}
        y={b:{k:torch.from_numpy(v[ids]) for k,v in self.stage['band_labels'][b].items()} for b in BANDS}
        opt=torch.optim.AdamW(model.parameters(),lr=.01)
        for step in range(2):
            out=model(batch_inputs(self.stage,ids,'cpu'),return_field=True)
            for band in BANDS:
                for k in self.stage['labels']:torch.testing.assert_close(out[band][k].sum((1,2)),out[band]['day'],rtol=2e-6,atol=1e-6)
                inactive=torch.from_numpy(~self.stage['masks']['xy']).flatten()
                self.assertEqual(float(out[band]['field'].flatten(-2)[...,inactive].detach().abs().sum()),0)
            loss,parts=loss_function(out,y,masks,self.stats,self.weights)
            opt.zero_grad();loss.backward()
            for head in model.extra.values():self.assertGreater(float(head.xy_out.weight.grad.abs().sum()),0)
            self.assertGreater(float(model.core.base.xy_out.weight.grad.abs().sum()),0)
            if step:self.assertGreater(float(model.core.engineering.gates.weight.grad.abs().sum()),0)
            opt.step()

    def test_high_only_exact_training_regression(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            old,_,_=original_fit(root/'old',self.stage,self.train,self.ev,42,self.weights,TEST_SETTINGS,'cpu','common',{},mode='engineering')
            fit(root/'new',self.stage,self.train,self.ev,self.stats,self.weights,TEST_SETTINGS,42,'high_only','cpu',{})
            new=predict_saved(root/'new',self.stage,self.ev,'cpu')
            for k in old:
                np.testing.assert_array_equal(old[k],new[k if k=='ids' else 'band3__'+k])

    def test_resume_identical_reject_changed_config_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args=(self.stage,self.train,self.ev,self.stats,self.weights,TEST_SETTINGS,43,'multilevel','cpu',{})
            fit(root/'full',*args)
            with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_INTERRUPTION'):fit(root/'resumed',*args,_stop_after_epoch=1)
            fit(root/'resumed',*args)
            a=predict_saved(root/'full',self.stage,self.ev,'cpu');b=predict_saved(root/'resumed',self.stage,self.ev,'cpu')
            for k in a:np.testing.assert_array_equal(a[k],b[k])
            with self.assertRaises(ValueError):
                fit(root/'resumed',self.stage,self.train,self.ev,self.stats,self.weights,{**TEST_SETTINGS,'lr':.01},43,'multilevel','cpu',{})
            with (root/'resumed'/'last_model.pth').open('ab') as f:f.write(b'TAMPER')
            with self.assertRaises(ValueError):predict_saved(root/'resumed',self.stage,self.ev,'cpu')

    def test_full_12_fit_evaluation_archive_and_completed_rerun(self):
        with tempfile.TemporaryDirectory() as d:
            out=execute(self.ctx,Path(d)/'result','cpu',TEST_SETTINGS,figures=False,synthetic=True)
            self.assertEqual(read_json(out/'runtime.json')['new_fits'],12)
            pc=pd.read_csv(out/'parameter_counts.csv')
            self.assertTrue((pc.groupby(['period','seed']).shared_and_high_initial_sha256.nunique()==1).all())
            cm=pd.read_csv(out/'confusion_matrices.csv');metrics=pd.read_csv(out/'classification_metrics.csv')
            for r in metrics.itertuples():
                part=cm[(cm.period==r.period)&(cm.method==r.method)&(cm.seed==r.seed)&(cm.unit==r.unit)]
                matrix=part.pivot(index='true_grade',columns='predicted_grade',values='count').to_numpy()
                tp=np.diag(matrix);den=matrix.sum(0)+matrix.sum(1)
                expected=np.divide(2*tp,den,out=np.zeros(4),where=den>0).mean()
                self.assertAlmostEqual(expected,r.macro_F1_4)
            with zipfile.ZipFile(out/'multilevel_results.zip') as z:
                import hashlib
                manifest=json.loads(z.read('ARCHIVE_MANIFEST.json'))
                self.assertEqual(set(z.namelist()),set(manifest)|{'ARCHIVE_MANIFEST.json'})
                self.assertTrue(any(n.startswith('evaluation_arrays/') for n in manifest))
                for name,digest in manifest.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)
            before=sha(out/'runtime.json');execute(self.ctx,out,'cpu',TEST_SETTINGS,figures=False,synthetic=True)
            self.assertEqual(sha(out/'runtime.json'),before)

    def test_lock_and_output_protection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with lock(root/'out'):
                with self.assertRaises(ValueError):
                    with lock(root/'out'):pass
            with self.assertRaises(ValueError):safe_output(root/'data'/'out',root,root/'joint',root/'source')

    def test_full_disk_source_preparation_matches_original_preprocessing(self):
        from .synthetic import write_source_project
        from .data import prepare
        with tempfile.TemporaryDirectory() as d:
            project,joint=write_source_project(Path(d)/'project')
            ctx=prepare(project,joint)
            self.assertEqual(set(ctx['stages']),{'A','B'})
            for period,stage in ctx['stages'].items():
                self.assertEqual(stage['audit'],ctx['ec']['audits'][period])
                for view in stage['labels']:
                    np.testing.assert_array_equal(stage['band_labels']['band3'][view],stage['labels'][view])
            ctx['ec']['evidence'].verify()


if __name__=='__main__':unittest.main(verbosity=2)
