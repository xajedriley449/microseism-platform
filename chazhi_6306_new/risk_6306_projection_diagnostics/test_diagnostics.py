"""Scientific invariants plus optional 18-model/30-control synthetic integration."""
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from risk_6306_projection_supervision.test_projection import fixture
from .common import (prepare_stage,fit_loss_stats,ProjectionNet,state_digest,sliced_table,completed,finish,
    setup,read_json,verify_baseline,select_period,inner_split,sha)
from .metrics import priors,conditional,time_scenarios,time_metrics,normalize
from .gradients import compare_vectors,diagnose_gradients,sample_strata
from .retrain import fit,candidate_weights


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.ctx=fixture(330)
        train,cls.ev=select_period(cls.ctx['samples'],'A');cls.train,cls.val=inner_split(train)
        cls.stage=prepare_stage(cls.ctx,cls.train,4,3)

    def test_prior_is_train_target_only(self):
        p=priors(self.stage,self.train);changed={**self.stage,'labels':{k:v.copy() for k,v in self.stage['labels'].items()}}
        for v in changed['labels'].values():v[self.val]*=900
        other=priors(changed,self.train)
        for k in p:np.testing.assert_equal(p[k],other[k])
        tc=self.stage['labels']['tx'][self.train].sum((0,2))
        np.testing.assert_allclose(p['time'],(tc+.5)/(tc.sum()+2))

    def test_tie_credit_rank_and_nll(self):
        count=np.array([[2,0,0,1],[0,1,0,0]])
        result=conditional(count,np.ones_like(count))
        self.assertAlmostEqual(result['event_top1'],.25);self.assertAlmostEqual(result['event_rank'],2.5)
        self.assertAlmostEqual(result['event_nll'],np.log(4));self.assertAlmostEqual(result['event_brier'],.75)
        self.assertEqual(conditional(np.zeros_like(count),count)['event_nll'],None)

    def test_counterfactual_preserves_totals(self):
        pred=dict(day=np.array([.1,2.]),time=np.array([[.01,.09],[1.8,.2]]))
        other=dict(day=np.array([3.,4.]),time=np.array([[2.,1.],[1.,3.]]))
        p=dict(time=np.array([.25,.75]),mean_rate=.3)
        s=time_scenarios(pred,p,other)
        for name,(rate,q) in s.items():np.testing.assert_allclose((rate[:,None]*q).sum(1),rate)
        np.testing.assert_equal(s['space_day_six_time'][0],other['day'])
        np.testing.assert_allclose(s['space_day_six_time'][1],normalize(pred['time']))
        np.testing.assert_equal(s['six_day_space_time'][0],pred['day'])
        self.assertNotEqual(time_metrics(np.array([[1,0],[0,1]]),s['model'][0],s['model'][1])['event_nll'],
                            time_metrics(np.array([[1,0],[0,1]]),s['same_day_train_time'][0],s['same_day_train_time'][1])['event_nll'])

    def test_gradient_alignment_and_weighting(self):
        vectors={k:torch.tensor(v,dtype=torch.float64) for k,v in dict(primary=[1.,0.],spatial=[-2.,0.],temporal=[0.,3.]).items()}
        r=compare_vectors(vectors,dict(primary=1.,spatial=1.,temporal=.5))
        self.assertEqual(r[0]['cosine'],-1.);self.assertEqual(r[1]['cosine'],0.)
        self.assertAlmostEqual(r[1]['weighted_right_over_primary'],1.5);self.assertTrue(r[3]['opposing'])

    def test_gradients_do_not_update_model(self):
        stats=fit_loss_stats(self.stage,self.train)
        model=ProjectionNet(self.stage['area'],3,4,stats['mean_daily_count'],4)
        before=state_digest(model)
        rows,audit=diagnose_gradients(model,self.stage,self.train,stats,(.3,.3),torch.device('cpu'),2,8)
        self.assertEqual(before,state_digest(model));self.assertEqual(len(rows),24)
        self.assertTrue(audit['model_unchanged']);self.assertTrue(all(p.grad is None for p in model.parameters()))
        a,_=sample_strata(self.stage,self.train,8);b,_=sample_strata(self.stage,self.train,8)
        for k in a:np.testing.assert_equal(a[k],b[k])

    def test_shards_reassemble_and_hash_tamper_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);rows=[dict(i=i,text='测试值'*20) for i in range(100)]
            parts=sliced_table(path,'rows',rows,1000)
            combined=pd.concat([pd.read_csv(path/p) for p in parts],ignore_index=True)
            pd.testing.assert_frame_equal(combined,pd.DataFrame(rows))
            self.assertTrue(all((path/p).stat().st_size<=1000 for p in parts))
            finish(path);self.assertTrue(completed(path))
            (path/parts[0]).write_text('tamper',encoding='utf-8')
            with self.assertRaises(Exception):completed(path)

    def test_protocol_change_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            setup(Path(tmp),dict(a=1));setup(Path(tmp),dict(a=1))
            with self.assertRaises(Exception):setup(Path(tmp),dict(a=2))

    def test_weight_zero_and_ramp(self):
        self.assertEqual(candidate_weights('space',.3,.3,45),(.3,0.))
        self.assertEqual(candidate_weights('six_ramp',.3,.3,1),(.3,0.))
        self.assertEqual(candidate_weights('six_ramp',.3,.3,15),(.3,.3))
        self.assertAlmostEqual(candidate_weights('six_weak',.3,.3,1)[1],.1)

    def test_interrupted_training_resumes_identically(self):
        settings=dict(epochs=3,hidden=4,batch_size=16,inference_batch=4,lr=.001,weight_decay=.0001,threads=2)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);args=(self.stage,self.train,self.val,42,'six_ramp',.3,.3,settings,torch.device('cpu'),(1,2,3))
            ref,_=fit(path/'continuous',*args)
            original=torch.save;calls=[0]
            def fail_third(*a,**kw):
                calls[0]+=1
                if calls[0]==3:raise RuntimeError('simulated power interruption before checkpoint 3')
                return original(*a,**kw)
            with patch('torch.save',side_effect=fail_third):
                with self.assertRaisesRegex(RuntimeError,'simulated'):fit(path/'interrupted',*args)
            resumed,_=fit(path/'interrupted',*args)
            self.assertEqual(ref,resumed)
            x=torch.load(path/'continuous'/'epochs/003/checkpoint.pth',weights_only=True)
            y=torch.load(path/'interrupted'/'epochs/003/checkpoint.pth',weights_only=True)
            for k in x['model']:torch.testing.assert_close(x['model'][k],y['model'][k],rtol=0,atol=0)
            self.assertTrue(fit(path/'interrupted',*args)[1])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--integration-baseline',type=Path);parser.add_argument('--output',type=Path)
    a=parser.parse_args();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticsTests))
    if not result.wasSuccessful():raise SystemExit(1)
    if a.integration_baseline:
        from .run import execute
        root=a.integration_baseline.resolve();protocol,fingerprints=verify_baseline(root)
        if protocol['source_run']!='SYNTHETIC_ONLY':raise ValueError('Integration fixture only accepts SYNTHETIC_ONLY baseline')
        if not a.output:raise ValueError('--output required for integration')
        ctx=fixture(330)
        execute(ctx,root,a.output.resolve(),protocol,fingerprints,'all','cpu',4,16,3,16)
        # Verify a fully completed run is reused with exactly the same protocol.
        execute(ctx,root,a.output.resolve(),protocol,fingerprints,'all','cpu',4,16,3,16)


if __name__=='__main__':main()
