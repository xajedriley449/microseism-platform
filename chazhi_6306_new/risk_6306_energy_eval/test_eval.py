"""Run: python -m unittest risk_6306_energy_eval.test_eval -v"""
from pathlib import Path
import contextlib
import io
import json
import tempfile
import unittest
import zipfile
import numpy as np
import pandas as pd
from .core import (energy_level, build_labels, average_precision, alarm_weights, score_group,
                   grade_diagnostics, dump, read_json, sha)
from .context import load_context, load_prediction, verify_old_scores
from .synthetic import make_fixture, reseal, oracle_ap, oracle_weights
from .run import execute, safe_output


class MetricTests(unittest.TestCase):
    def test_thresholds_and_maximum_grade(self):
        np.testing.assert_array_equal(energy_level([0,999,1000,9999,10000,99999,100000]),[0,0,1,1,2,2,3])
        e=pd.DataFrame(dict(day_index=[0,0,0,1],y_index=[0]*4,x_index=[0,0,1,0],time_bin=[0,1,2,0],
                            energy_J=[1000,100000,10000,999]))
        labels,cells,days=build_labels(e,3,(1,2))
        np.testing.assert_array_equal(cells[:,0],[[3,2],[0,0],[0,0]])
        np.testing.assert_array_equal(days,[3,0,0])
        self.assertEqual(labels['band1']['xy'].sum(),1)
        self.assertEqual(labels['band3']['xy'].sum(),1)
        self.assertEqual(labels['lt1e3_catalog_events']['xy'].sum(),1)
        np.testing.assert_array_equal(labels['ge1e3']['xy'],sum(labels[b]['xy'] for b in ('band1','band2','band3')))

    def test_ap_ties_and_no_positives(self):
        self.assertIsNone(average_precision([0,0],[.2,.1]))
        self.assertAlmostEqual(average_precision([1,0,1,0],[.5,.5,.1,.1]),.5)
        rng=np.random.default_rng(7)
        for _ in range(20):
            y=rng.integers(0,2,40);s=rng.integers(0,5,40)
            self.assertAlmostEqual(average_precision(y,s),oracle_ap(y,s),places=14)

    def test_exact_area_with_ties_partial_cells_inactive(self):
        area=np.array([[1.,3.,2.,0.]])
        s=np.array([[3.,3.,1.,99.]])
        w=alarm_weights(s,area,.25)
        np.testing.assert_allclose(w,[[.375,.375,0,0]])
        self.assertAlmostEqual((w*area).sum()/area.sum(),.25)
        for f in [0,.048582995951417005,.5,1]:
            np.testing.assert_allclose(alarm_weights(s,area,f),oracle_weights(s,area,f))
        np.testing.assert_allclose(alarm_weights(np.ones_like(area),area,.2),[[.2,.2,.2,0]])

    def test_empty_event_metrics_and_grade_zero(self):
        area=np.ones((1,2));scores=dict(xy=np.zeros((2,1,2)),day=np.zeros(2),time=np.zeros((2,4)))
        xy=np.zeros((2,1,2));tc=np.zeros((2,4))
        row,_=score_group(scores,xy,tc,area,{'5':.05})
        self.assertIsNone(row['cell_AP']);self.assertIsNone(row['recall_top5'])
        w={'5':np.full((2,1,2),.05)}
        rows=grade_diagnostics(scores,w,np.zeros_like(xy,int),np.zeros(2,int),area)
        cellzero=[r for r in rows if r['unit']=='cell_day' and r['true_grade']==0][0]
        self.assertEqual(cellzero['alarm_area_share_on_grade_top5'],1.)

    def test_pooled_recall_is_event_weighted(self):
        scores=dict(xy=np.array([[[1.,0.]],[[0.,1.]]]),day=np.array([1.,0.]),time=np.ones((2,4)))
        xy=np.array([[[1,0]],[[9,0]]]);tc=np.array([[1,0,0,0],[9,0,0,0]])
        row,_=score_group(scores,xy,tc,np.ones((1,2)),{'5':.5})
        self.assertAlmostEqual(row['recall_top5'],.1)
        self.assertNotEqual(row['recall_top5'],.5)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.project,self.joint=make_fixture(self.root/'project')

    def tearDown(self): self.temp.cleanup()

    def test_full_24_cache_workflow_archive_and_no_input_mutation(self):
        before={str(p):sha(p) for p in self.project.rglob('*') if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()):
            out=execute(self.project,self.joint,self.root/'result',figures=False)
        self.assertEqual(read_json(out/'completed.json')['status'],'energy_evaluation_complete')
        self.assertEqual(read_json(out/'SUMMARY.json')['cached_predictions'],24)
        m=pd.read_csv(out/'stratified_metrics.csv')
        self.assertEqual(len(m),3*8*(12+3))
        repro=pd.read_csv(out/'audit'/'high_energy_reproduction.csv')
        self.assertEqual(len(repro),24*15);self.assertTrue(repro.passed.all())
        # Each model uses the same events; seeds do not multiply the independent count.
        g=m[(m.period=='AB') & (m.group=='band3') & (m.arm=='common_engineering')]
        self.assertEqual(g.events.nunique(),1)
        for key,part in m[m.arm=='uniform_area'].groupby(['period','group']):
            if part.events.iloc[0]: self.assertAlmostEqual(part.recall_top5.iloc[0],part.area_top5.iloc[0])
        with zipfile.ZipFile(out/'energy_eval_results.zip') as z:
            manifest=json.loads(z.read('ARCHIVE_MANIFEST.json'))
            import hashlib
            self.assertEqual(set(manifest)|{'ARCHIVE_MANIFEST.json'},set(z.namelist()))
            for name,digest in manifest.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)
        for name,digest in before.items():self.assertEqual(sha(name),digest)
        # The static training-only baseline is independently reconstructed from the fixture.
        # A training high-energy events occupy cells (1,0) and (0,1), regardless of evaluation events.
        ctx=load_context(self.project,self.joint)
        train,ids=ctx['periods']['A']; xy=ctx['labels']['ge1e5']['xy']
        train_score=-np.expm1(-xy[train].mean(0))
        weight=oracle_weights(train_score,ctx['area'],ctx['fractions']['5'])
        expected=(xy[ids]*weight).sum()/xy[ids].sum()
        actual=m[(m.period=='A') & (m.group=='ge1e5') & (m.arm=='history_ge1e5')].recall_top5.iloc[0]
        self.assertAlmostEqual(actual,expected)

    def test_prediction_hash_tampering_rejected(self):
        ctx=load_context(self.project,self.joint)
        path=self.joint/'predictions'/'A_common_micro_seed42.npz'
        path.write_bytes(path.read_bytes()+b'tamper')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):load_prediction(ctx,'A','common_micro',42)

    def test_wrong_prediction_date_order_rejected_even_with_updated_hash(self):
        path=self.joint/'predictions'/'A_common_micro_seed42.npz'
        with np.load(path) as z: data={k:z[k].copy() for k in z.files}
        data['ids']=data['ids'][::-1];np.savez_compressed(path,**data);reseal(self.joint)
        with self.assertRaises(AssertionError):load_prediction(load_context(self.project,self.joint),'A','common_micro',42)

    def test_changed_original_scores_rejected(self):
        path=self.joint/'metrics.csv';m=pd.read_csv(path);m.loc[0,'recall_top5']+=.1;m.to_csv(path,index=False);reseal(self.joint)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'reproduction failed'):
                execute(self.project,self.joint,self.root/'bad',figures=False)
        self.assertFalse((self.root/'bad'/'completed.json').exists())

    def test_unknown_status_retained_and_outside_domain_excluded(self):
        ctx=load_context(self.project,self.joint)
        self.assertEqual(len(ctx['excluded_events']),1)
        self.assertTrue(ctx['samples'].monitoring_status.eq('unknown').all())
        self.assertFalse(ctx['events'].energy_J.eq(900000).any())

    def test_output_protection(self):
        for output in [self.joint,self.joint/'child',self.project,self.project/'input_6306_levels'/'new']:
            with self.assertRaises(ValueError):safe_output(output,self.project,self.joint,self.project/'output_6306_rotated_v1'/'session_synthetic')

    def test_audit_only_does_not_claim_prediction_evaluation(self):
        with contextlib.redirect_stdout(io.StringIO()):
            out=execute(self.project,self.joint,self.root/'audit',figures=False,audit_only=True)
        self.assertFalse((out/'stratified_metrics.csv').exists())
        self.assertFalse(read_json(out/'SUMMARY.json')['predictions_evaluated'])


if __name__=='__main__':unittest.main(verbosity=2)
