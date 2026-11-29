import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import torch
from ._base.synthetic import make_stage
from ._base.model import Network,state_digest
from ._base.loss import objective as base_objective
from ._base.train import fit as original_fit
from .loss import (objective,normalizers,total_energy_loss,total_energy_scale,
                   tweedie_mean_deviance,daily_energy)
from .train import fit,predict
from .selection import choose_positive,choose
from .diagnostics import daily_records
from .energy_diagnostics import PRIMARY,energy_daily_columns,summarize_energy,paired_energy_intervals
from .run import DEFAULTS
from .utils import sha


class TotalEnergyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.stage=make_stage();cls.stats=cls.stage.train_stats();cls.norms=normalizers(cls.stage,cls.stats)

    def test_sum_raw_joules_before_loss_and_scaling(self):
        pred=torch.tensor([1000.,10000.,100000.],dtype=torch.float64).reshape(1,3,1,1,1)
        target=torch.tensor([2000.,9000.,100000.],dtype=torch.float64).reshape_as(pred)
        self.assertEqual(daily_energy(pred).item(),111000.)
        self.assertAlmostEqual(total_energy_loss(pred,target,70000.).item(),0.,places=14)
        self.assertGreater((pred-target).abs().sum().item(),0)

    def test_total_score_is_not_sum_of_band_or_voxel_scores(self):
        pred=torch.tensor([1.,3.,0.,0.,0.,0.],dtype=torch.float64).reshape(1,3,1,1,2)
        target=torch.tensor([2.,2.,0.,0.,0.,0.],dtype=torch.float64).reshape_as(pred)
        self.assertEqual(total_energy_loss(pred,target,1).item(),0.)
        self.assertGreater(tweedie_mean_deviance(pred,target).sum().item(),0.)

    def test_mean_score_optimum_and_unit_scaling(self):
        mu=torch.tensor([2.,2.],dtype=torch.float64,requires_grad=True);y=torch.tensor([0.,4.],dtype=torch.float64)
        score=tweedie_mean_deviance(mu,y).mean();score.backward()
        self.assertAlmostEqual(mu.grad.sum().item(),0.,places=12)
        self.assertLess(score.item(),tweedie_mean_deviance(torch.ones_like(mu),y).mean().item())
        p=torch.full((2,3,1,1,1),2/3,dtype=torch.float64);t=torch.zeros_like(p);t[1,0]=4
        self.assertAlmostEqual(total_energy_loss(p,t,4).item(),total_energy_loss(p,t,1).item()/2)

    def test_scale_uses_only_training_targets_including_zeros(self):
        class Fake:
            train=np.array([10,12,15])
            def targets(self,ids):
                assert set(ids)<=set(self.train)
                e=np.array([{10:0.,12:6.,15:12.}[i] for i in ids]).reshape(-1,1,1,1,1)
                return np.zeros_like(e),e
        result=total_energy_scale(Fake());self.assertEqual(result['scale_J'],6.);self.assertEqual(result['training_days'],3)
        class Zero(Fake):
            def targets(self,ids):return np.zeros((len(ids),3,1,1,1)),np.zeros((len(ids),3,1,1,1))
        self.assertEqual(total_energy_scale(Zero())['scale_J'],1.)

    def test_extreme_energy_finite_score_and_gradients(self):
        pred=torch.tensor([0.,1e-30,1e12],dtype=torch.float64).reshape(3,1,1,1,1).repeat(1,3,1,1,1).requires_grad_()
        truth=torch.zeros_like(pred);truth[0,2]=1e6;truth[2,2]=1e10
        score=total_energy_loss(pred,truth,1e5);score.backward()
        self.assertTrue(torch.isfinite(score));self.assertTrue(torch.isfinite(pred.grad).all())
        with self.assertRaises(ValueError):total_energy_loss(pred,truth,0)
        with self.assertRaises(ValueError):total_energy_loss(pred,truth,float('nan'))

    def test_auxiliary_reaches_backbone_and_both_existing_heads(self):
        s=self.stage;m=Network(s,self.stats,'coupled',4,42)
        x={k:torch.from_numpy(v) for k,v in s.inputs([20,21]).items()};_,e=s.targets([20,21]);before=state_digest(m)
        total_energy_loss(m(x)['energy'],torch.tensor(e),self.norms['total_energy']['scale_J']).backward()
        for part in (m.backbone,m.count_head,m.second_head):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in part.parameters() if p.grad is not None),0)
        self.assertEqual(before,state_digest(m))

    def test_zero_alpha_exact_original_loss_and_gradients(self):
        s=self.stage;c,e=s.targets([20,21]);x={k:torch.from_numpy(v) for k,v in s.inputs([20,21]).items()}
        models=[Network(s,self.stats,'coupled',4,42) for _ in range(2)];c=torch.tensor(c);e=torch.tensor(e,dtype=torch.float32)
        a,_=base_objective(models[0](x),c,e,'coupled',self.norms)
        b,parts=objective(models[1](x),c,e,'coupled',self.norms,0)
        self.assertEqual(set(parts),{'count','energy','total_energy','weighted_total_energy'})
        self.assertTrue(torch.equal(a,b));a.backward();b.backward()
        for p,q in zip(models[0].parameters(),models[1].parameters()):
            if p.grad is None:self.assertIsNone(q.grad)
            else:torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)

    def test_alpha_zero_training_matches_original_checkpoint(self):
        settings=dict(DEFAULTS,epochs=1,hidden=4,batch_size=5,threads=1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            original_fit(root/'old',self.stage,self.stats,self.norms,'coupled',42,settings,'cpu','test')
            fit(root/'new',self.stage,self.stats,self.norms,'coupled',42,settings,'cpu','test',alpha=0)
            a=torch.load(root/'old/model.pth',weights_only=True)['model'];b=torch.load(root/'new/model.pth',weights_only=True)['model']
            for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_positive_selection_uses_total_energy_not_grade_or_AB(self):
        rows=[dict(alpha=0.,**{PRIMARY:.1}),dict(alpha=.1,grade_NLL=999.,**{PRIMARY:.8}),
              dict(alpha=.3,grade_NLL=0.,**{PRIMARY:.8}),dict(alpha=1.,A_B_score=-999,**{PRIMARY:1.})]
        self.assertEqual(choose_positive(rows)['alpha'],.1)
        self.assertGreater(choose_positive(rows)[PRIMARY],rows[0][PRIMARY])
        with self.assertRaises(ValueError):choose_positive([dict(alpha=.1,**{PRIMARY:np.nan})])

    def test_selection_rejects_formal_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):choose(self.stage,temp,DEFAULTS,'cpu','test')

    def test_daily_energy_diagnostics_zero_days_and_ratio(self):
        pred=np.array([1.,3.]);obs=np.array([0.,4.])
        f=pd.DataFrame(dict(predicted_energy_total_J=pred,observed_energy_total_J=obs,**energy_daily_columns(pred,obs)))
        s=summarize_energy(f);self.assertEqual(s['total_energy_predicted_observed_ratio'],1)
        self.assertEqual(s['total_energy_daily_bias_J'],0);self.assertEqual(s['total_energy_daily_MAE_J'],1)
        self.assertGreater(s[PRIMARY],0)
        f['observed_energy_total_J']=0;self.assertTrue(np.isnan(summarize_energy(f)['total_energy_predicted_observed_ratio']))

    def test_paired_intervals_preserve_seeds_and_period_boundaries(self):
        rows=[]
        for period,start,offset in [('A','2023-01-01',1),('B','2023-07-01',100)]:
            for seed in (42,43):
                for arm,delta in [('coupled_base',0),('coupled_total',2)]:
                    for day in pd.date_range(start,periods=5):
                        pred=np.array([offset+delta]);truth=np.array([offset])
                        row=dict(period=period,arm=arm,seed=seed,date=day.strftime('%Y-%m-%d'),
                                 predicted_energy_total_J=pred[0],observed_energy_total_J=truth[0])
                        row.update({k:v[0] for k,v in energy_daily_columns(pred,truth).items()});rows.append(row)
        f=pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as temp:
            result=paired_energy_intervals(f,Path(temp),20)
            self.assertEqual(set(result.period),{'A','B','AB'})
            x=result[result.metric=='total_energy_daily_MAE_J'];np.testing.assert_allclose(x.difference_left_minus_right,2)
            np.testing.assert_allclose(x.lower,2);np.testing.assert_allclose(x.upper,2)
            with self.assertRaises(ValueError):paired_energy_intervals(f.iloc[1:],Path(temp),5)

    def test_augmented_resume_and_derived_export(self):
        s=self.stage;settings=dict(DEFAULTS,epochs=2,hidden=4,batch_size=5,threads=1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            fit(root/'whole',s,self.stats,self.norms,'coupled',42,settings,'cpu','test',alpha=.3)
            fit(root/'resume',s,self.stats,self.norms,'coupled',42,settings,'cpu','test',alpha=.3,stop_after=1)
            fit(root/'resume',s,self.stats,self.norms,'coupled',42,settings,'cpu','test',alpha=.3)
            a=torch.load(root/'whole/model.pth',weights_only=True)['model'];b=torch.load(root/'resume/model.pth',weights_only=True)['model']
            for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            path=root/'prediction.npz';predict(root/'whole',s,s.evaluation,'cpu',path);before=sha(path)
            frame=daily_records(s,path,'coupled_total',42);score=summarize_energy(frame)
            self.assertEqual(len(frame),len(s.evaluation));self.assertEqual(score['days'],len(s.evaluation))
            np.testing.assert_allclose(frame[[f'P_grade{j}' for j in range(4)]].sum(1),1,atol=1e-10)
            np.testing.assert_allclose(frame[['Q1_J','Q2_J','Q3_J']].sum(1),frame.predicted_energy_total_J)
            self.assertTrue(np.isfinite(frame[PRIMARY]).all());self.assertEqual(before,sha(path))
            with self.assertRaises(ValueError):fit(root/'whole',s,self.stats,self.norms,'coupled',42,settings,'cpu','test',alpha=.1)


if __name__=='__main__':unittest.main(verbosity=2)
