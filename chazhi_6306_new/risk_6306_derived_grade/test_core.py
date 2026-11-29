import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from ._base.synthetic import make_stage
from ._base.model import Network,state_digest
from ._base.loss import objective as base_objective,normalizers
from ._base.metrics import grade_probabilities
from ._base.train import fit as original_fit
from .loss import objective,grade_nll,daily_labels,daily_log_probabilities
from .train import fit,predict
from .selection import choose_positive,choose
from .diagnostics import daily_records,summarize
from .run import DEFAULTS
from .utils import sha


class DerivedGradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.stage=make_stage();cls.stats=cls.stage.train_stats();cls.norms=normalizers(cls.stage,cls.stats)

    def test_grade_formulas_match_evaluation(self):
        rates=torch.tensor([[.1,.2,.3],[1.,2.,3.]],dtype=torch.float64)
        field=(rates/8)[:,:,None,None,None].expand(-1,-1,2,2,2)
        actual=daily_log_probabilities(field).exp().numpy()
        np.testing.assert_allclose(actual,grade_probabilities(rates.numpy()),rtol=1e-12)
        np.testing.assert_allclose(actual.sum(1),1,atol=1e-12)

    def test_spatial_sum_precedes_probability(self):
        field=torch.ones((1,3,1,1,2),dtype=torch.float64)*.2
        p=daily_log_probabilities(field).exp()[0,3]
        self.assertAlmostEqual(p.item(),1-np.exp(-.4))
        self.assertNotAlmostEqual(p.item(),2*(1-np.exp(-.2)))

    def test_labels_include_all_four_grades_and_multiple_events(self):
        y=torch.zeros((4,3,1,1,1));y[1,0]=4;y[2,0]=2;y[2,1]=1;y[3,2]=1
        self.assertEqual(daily_labels(y).tolist(),[0,1,2,3])

    def test_extreme_rates_have_finite_values_and_gradients(self):
        rates=torch.tensor([[0.,0.,0.],[1e-30,1e-30,1e-30],[1e6,2e6,3e6]],dtype=torch.float64).reshape(3,3,1,1,1).requires_grad_()
        y=torch.zeros_like(rates);y[0,0]=1;y[1,2]=1
        loss=grade_nll(rates,y);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(rates.grad).all())
        np.testing.assert_allclose(daily_log_probabilities(rates).exp().detach().numpy().sum(1),1,atol=1e-10)

    def test_grade_loss_reaches_count_and_backbone_without_new_head(self):
        s=self.stage;m=Network(s,self.stats,'coupled',4,42)
        x={k:torch.from_numpy(v) for k,v in s.inputs([20,21]).items()};c,_=s.targets([20,21])
        before=state_digest(m);grade_nll(m(x)['count'],torch.tensor(c)).backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in m.backbone.parameters() if p.grad is not None),0)
        self.assertGreater(sum(p.grad.abs().sum().item() for p in m.count_head.parameters() if p.grad is not None),0)
        self.assertTrue(all(p.grad is None for p in m.second_head.parameters()))
        self.assertEqual(before,state_digest(m))

    def test_zero_alpha_preserves_exact_original_loss_and_gradients(self):
        s=self.stage;c,e=s.targets([20,21]);x={k:torch.from_numpy(v) for k,v in s.inputs([20,21]).items()}
        models=[Network(s,self.stats,'coupled',4,42) for _ in range(2)]
        c=torch.tensor(c);e=torch.tensor(e,dtype=torch.float32)
        a,_=base_objective(models[0](x),c,e,'coupled',self.norms)
        b,_=objective(models[1](x),c,e,'coupled',self.norms,0)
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
            a=torch.load(root/'old/model.pth',weights_only=True)['model']
            b=torch.load(root/'new/model.pth',weights_only=True)['model']
            for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_positive_alpha_selection_ties_and_no_cherry_picking(self):
        rows=[dict(alpha=0.,grade_NLL=.1),dict(alpha=.1,grade_NLL=.8),
              dict(alpha=.3,grade_NLL=.8),dict(alpha=1.,grade_NLL=1.,A_B_score=-999)]
        self.assertEqual(choose_positive(rows)['alpha'],.1)
        # A poor positive candidate is still reported against the better zero control.
        self.assertGreater(choose_positive(rows)['grade_NLL'],rows[0]['grade_NLL'])
        with self.assertRaises(ValueError):choose_positive([dict(alpha=.1,grade_NLL=np.nan)])

    def test_selection_rejects_formal_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):choose(self.stage,temp,DEFAULTS,'cpu','test')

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
            frame=daily_records(s,path,'coupled_grade',42);score=summarize(frame)
            self.assertEqual(len(frame),len(s.evaluation));self.assertEqual(score['days'],len(s.evaluation))
            np.testing.assert_allclose(frame[[f'P_grade{j}' for j in range(4)]].sum(1),1,atol=1e-10)
            np.testing.assert_allclose(frame[['lambda1','lambda2','lambda3']].sum(1),frame.predicted_count_total)
            self.assertTrue(np.isfinite(frame.grade_NLL).all());self.assertEqual(before,sha(path))
            with self.assertRaises(ValueError):fit(root/'whole',s,self.stats,self.norms,'coupled',42,settings,'cpu','test',alpha=.1)


if __name__=='__main__':unittest.main(verbosity=2)
