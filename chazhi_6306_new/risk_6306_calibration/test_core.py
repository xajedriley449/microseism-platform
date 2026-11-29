"""Numerical, causal, cache-integrity and decision-policy regression tests."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .calibration import transform,EnergyCurve,fit_calibration,budget_threshold,invariance,totals
from .evaluation import blocks,grade_nll,depth_audit,evaluate_one,TIME_BUDGETS
from ._base.metrics import alarm_weights,grade_probabilities
from ._base.data import LOWER,UPPER
from ._base.utils import dump,setup,finish,verified,save_npz,sha
from ._base.train import fit,predict
from ._base.loss import normalizers,aggregate
from .synthetic import make_stages
from .sources import load_prediction,check_stage_model
from .report import paired_intervals

class NumericalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.rng=np.random.default_rng(3)
        self.c=self.rng.uniform(.01,2,(10,3,2,3,4))
        self.q=self.c*LOWER[None,:,None,None,None]*3
        self.pred=dict(count=self.c,energy=self.q)
        self.volume=self.rng.uniform(1,4,(2,3,4))
    def test_identity_coherent(self):
        p=transform(self.pred,[1]*3,[1]*3)
        np.testing.assert_array_equal(p['energy'],self.q);np.testing.assert_array_equal(p['count'],self.c)
    def test_bounds_after_scale(self):
        p=transform(self.pred,[.1,10,2],[10,.1,.1])
        self.assertTrue(np.all(p['energy']>=p['count']*LOWER[None,:,None,None,None]))
        self.assertTrue(np.all(p['energy'][:,:2]<=p['count'][:,:2]*UPPER[None,:2,None,None,None]))
    def test_zero_count_forces_zero_energy(self):
        p=dict(count=np.zeros_like(self.c),energy=self.q)
        self.assertEqual(transform(p,[1]*3,[1]*3)['energy'].sum(),0)
    def test_energy_only_no_invented_counts(self):
        p=transform(dict(energy=self.q),[1]*3,[2]*3)
        self.assertNotIn('count',p);np.testing.assert_allclose(p['energy'],2*self.q)
    def test_projection_is_distinct_from_calibration(self):
        p=dict(count=self.c,energy=self.q*.001)
        projected=transform(p,[1]*3,[1]*3)
        self.assertFalse(np.array_equal(projected['energy'],p['energy']))
        np.testing.assert_array_equal(projected['count'],p['count'])
    def test_reject_bad_coefficients(self):
        for a in ([0,1,1],[-1,1,1],[np.inf,1,1]):
            with self.assertRaises(ValueError):transform(self.pred,a,[1]*3)
    def test_curve_equals_direct_clipping(self):
        self.c[0,0,0,0,0]=0;self.q[1,1,0,0,0]=0
        for j in range(3):
            curve=EnergyCurve(self.c[:,j],self.q[:,j],j)
            for a,b in ((.1,10),(2,.13),(1,1),(10,10),(.3,2.9)):
                direct=totals(transform(self.pred,[a]*3,[b]*3)['energy'])[:,j]
                np.testing.assert_allclose(curve(a,b),direct,rtol=1e-12,atol=1e-6)
    def test_rank_shape_invariance(self):
        inv=invariance(self.pred,transform(self.pred,[.15,9,3],[2,.4,1]),self.volume)
        self.assertEqual(inv['rank_reversals'],0)
        self.assertLess(inv['max_normalized_shape_error'],1e-12)
    def test_float32_raw_identity(self):
        p={k:v.astype(np.float32) for k,v in self.pred.items()}
        self.assertEqual(invariance(p,p,self.volume)['max_normalized_shape_error'],0)
    def test_detect_spatial_change(self):
        p=transform(self.pred,[1]*3,[1]*3);p['count'][0,0,0,0,0]*=10
        with self.assertRaises(ValueError):invariance(self.pred,p,self.volume)
    def test_exact_physical_volume_budget(self):
        weights=alarm_weights(self.c[0,2],self.volume)
        np.testing.assert_allclose((weights*self.volume).sum((1,2,3))/self.volume.sum(),[.01,.025,.05,.1,.2])
    def test_scale_does_not_change_budget_coverage(self):
        np.testing.assert_allclose(alarm_weights(self.c[0,2],self.volume),alarm_weights(self.c[0,2]*2.7,self.volume),atol=1e-12)
    def test_uniform_ties_are_fractional(self):
        weights=alarm_weights(self.volume*3,self.volume)
        np.testing.assert_allclose(weights[0],.01)
    def test_no_alert_on_all_tied_DEV(self):
        self.assertEqual(int((np.ones(20)>budget_threshold(np.ones(20),.2)).sum()),0)
    def test_temporal_budget_not_exceeded(self):
        x=np.r_[np.arange(15),[14]*5]
        for budget in TIME_BUDGETS:
            self.assertLessEqual((x>budget_threshold(x,budget)).sum(),int(len(x)*budget))
    def test_test_workload_is_not_topk_forced(self):
        t=budget_threshold(np.arange(20),.1)
        self.assertEqual((np.ones(30)*100>t).mean(),1)
    def test_block_aggregation_matches_training(self):
        x=self.rng.random((3,3,3,5,7))
        for k in (2,4):np.testing.assert_allclose(blocks(x,k),aggregate(torch.tensor(x),k).numpy(),rtol=1e-14)
    def test_stable_grade_nll(self):
        c=np.array([1.,2.,3.]);truth=np.array([0,0,1.])
        self.assertAlmostEqual(float(grade_nll(c,truth)),-np.log(grade_probabilities(c[None])[0,3]))
        self.assertTrue(np.isfinite(grade_nll(np.array([0.,0.,1e-100]),truth)))
    def test_grade_probabilities_normalize(self):
        p=grade_probabilities(self.c);np.testing.assert_allclose(p.sum(-1),1)

class CausalityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.s=make_stages()[0]
        self.yc,self.ye=self.s.targets(self.s.evaluation)
        prior=self.s.volume/self.s.volume.sum();n=len(self.s.evaluation);stats=self.s.train_stats()
        self.p={'count':np.broadcast_to(np.array(stats['mean_daily_count'])[None,:,None,None,None]*prior,(n,3,*prior.shape)).copy(),
                'energy':np.broadcast_to(np.array(stats['mean_daily_energy_J'])[None,:,None,None,None]*prior,(n,3,*prior.shape)).copy()}
        self.norms=normalizers(self.s,stats);self.dates=self.s.dates[self.s.evaluation]
    def test_fit_only_DEV_before_2023(self):
        with self.assertRaises(ValueError):fit_calibration(self.p,self.yc,self.ye,self.dates,self.norms,stage_name='A')
        with self.assertRaises(ValueError):fit_calibration(self.p,self.yc,self.ye,['2023-01-01']*len(self.dates),self.norms)
    def test_reject_shuffled_dates(self):
        with self.assertRaises(ValueError):fit_calibration(self.p,self.yc,self.ye,self.dates[::-1],self.norms)
    def test_frozen_split_factors_finite(self):
        x=fit_calibration(self.p,self.yc,self.ye,self.dates,self.norms)
        self.assertLess(x['fit_end'],x['selection_start']);self.assertFalse(x['uses_A_B_labels'])
        self.assertEqual(x['fit_days']+x['selection_days'],len(self.dates))
        self.assertTrue(np.isfinite(x['a']+x['b']).all())
    def test_holdout_does_not_change_unshrunk_fit(self):
        x=fit_calibration(self.p,self.yc,self.ye,self.dates,self.norms)
        yc=self.yc.copy();ye=self.ye.copy();n=x['fit_days'];yc[n:]*=20;ye[n:]*=20
        y=fit_calibration(self.p,yc,ye,self.dates,self.norms)
        np.testing.assert_array_equal(x['fit_a'],y['fit_a']);np.testing.assert_array_equal(x['fit_b'],y['fit_b'])
    def test_prediction_dates_verified(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.npz';save_npz(p,ids=self.s.evaluation,dates=self.dates,**self.p)
            load_prediction(p,self.s)
            save_npz(p,ids=self.s.evaluation,dates=self.dates[::-1],**self.p)
            with self.assertRaises(ValueError):load_prediction(p,self.s)
    def test_no_mass_outside_domain(self):
        p={k:v.copy() for k,v in self.p.items()};p['count'][:,:,self.s.volume==0]=1
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'p.npz';save_npz(f,ids=self.s.evaluation,dates=self.dates,**p)
            with self.assertRaises(ValueError):load_prediction(f,self.s)
    def test_source_training_ids_verified(self):
        cfg=dict(train_ids=self.s.train.tolist(),eval_ids=self.s.evaluation.tolist(),stats=self.s.train_stats())
        check_stage_model(self.s,cfg);cfg['train_ids']=cfg['train_ids'][1:]
        with self.assertRaises(ValueError):check_stage_model(self.s,cfg)
    def test_depth_audit_retains_all_events(self):
        result=depth_audit(self.s)
        expected=self.s.events[self.s.events.day_index.isin(self.s.evaluation)&self.s.events.band.ge(0)]
        self.assertEqual(len(result),len(expected));self.assertIn('quality_conclusion',result)
    def test_coefficient_fit_does_not_mutate_predictions(self):
        copy={k:v.copy() for k,v in self.p.items()};fit_calibration(self.p,self.yc,self.ye,self.dates,self.norms)
        for k in copy:np.testing.assert_array_equal(copy[k],self.p[k])

class IntegrityTests(unittest.TestCase):
    def test_completed_hash_detects_change(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);dump(p/'a.json',dict(x=1));finish(p,['a.json']);self.assertTrue(verified(p))
            dump(p/'a.json',dict(x=2))
            with self.assertRaises(ValueError):verified(p)
    def test_immutable_output_configuration(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'out';setup(p,dict(a=1));setup(p,dict(a=1))
            with self.assertRaises(ValueError):setup(p,dict(a=2))
    def test_epoch_resume_matches_uninterrupted(self):
        s=make_stages()[0];stats=s.train_stats();norms=normalizers(s,stats)
        settings=dict(epochs=2,hidden=4,batch_size=8,lr=.001,weight_decay=.0001,gradient_clip=5.,threads=1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);fit(p/'a',s,stats,norms,'count_fixed',42,settings,'cpu','test',stop_after=1)
            fit(p/'a',s,stats,norms,'count_fixed',42,settings,'cpu','test')
            fit(p/'b',s,stats,norms,'count_fixed',42,settings,'cpu','test')
            predict(p/'a',s,s.evaluation,'cpu',p/'a.npz');predict(p/'b',s,s.evaluation,'cpu',p/'b.npz')
            with np.load(p/'a.npz') as a,np.load(p/'b.npz') as b:
                np.testing.assert_array_equal(a['count'],b['count']);np.testing.assert_array_equal(a['energy'],b['energy'])

if __name__=='__main__':unittest.main(verbosity=2)
