from pathlib import Path
import sys,tempfile,unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probes as p
from diagnose import predict_cases,scores,inner_plan
from test_views import fixture
from test_rotated import rotated_fixture


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        base,events=fixture();r,s=rotated_fixture(events)
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'rot.csv';r.to_csv(f,index=False);matched,_=p.prep.match_rotated(events,f,s)
        cls.ctx,cls.events,grid,cls.mass,_=p.prep.rebuild(base,matched);cls.ctx['grid']=grid
        cls.views,cls.audit=p.prep.build_views(cls.ctx,cls.events,cls.mass,'A')

    def model(self):
        torch.manual_seed(42)
        return p.ProbeNet(.01,.05,self.ctx['arr']['cell_area_m2']).eval()

    def inputs(self,ids=(31,32)):
        return {k:torch.from_numpy(v) for k,v in p.prep.original.window(self.views,list(ids),'six').items()}

    def test_exposed_forward_exactly_matches_original(self):
        model=self.model();x=self.inputs()
        for a,b in zip(model(x),model.decode(model.encode(x))):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(sum(v.numel() for v in model.parameters()),43938)

    def test_input_and_feature_zero_are_different_with_bias(self):
        model=self.model();x=self.inputs();e=model.encode(x)
        with torch.no_grad():
            model.temporal['tx'].layers[2].bias.fill_(.7)
        e=model.encode(x)
        a=p.intervention(model,x,e,dict(kind='input_zero',axes=['tx'],repeat=0),[31,32])
        b=p.intervention(model,x,e,dict(kind='feature_zero',axes=['tx'],repeat=0),[31,32])
        self.assertGreater(float((a[1]-b[1]).abs().max().detach()),1e-7)

    def test_reverse_uses_correct_time_axis(self):
        x=self.inputs();case=dict(kind='reverse',axes=list(p.SPATIAL+p.TEMPORAL),repeat=0)
        y=p.transform(x,case,[31,32])
        torch.testing.assert_close(y['xy'][:,0],x['xy'][:,-1])
        torch.testing.assert_close(y['tx'][:,:,0],x['tx'][:,:,-1])
        for k in x:torch.testing.assert_close(p.transform(y,case,[31,32])[k],x[k])

    def test_shuffle_deterministic_and_batch_independent(self):
        x=self.inputs();case=dict(kind='shuffle',axes=list(p.SPATIAL+p.TEMPORAL),repeat=2)
        y=p.transform(x,case,[31,32]);one=p.transform({k:v[1:] for k,v in x.items()},case,[32])
        for k in x:torch.testing.assert_close(y[k][1:],one[k])
        perms=p.historical_permutations([31,32],2)
        for j in range(2):
            np.testing.assert_array_equal(np.sort(perms[j]),np.arange(10))
            torch.testing.assert_close(y['xy'][j,0],x['xy'][j,int(perms[j,0])])
            torch.testing.assert_close(y['tx'][j,:,0],x['tx'][j,:,int(perms[j,0])])

    def test_single_branch_perturbation_preserves_other_inputs(self):
        x=self.inputs();before={k:v.clone() for k,v in x.items()}
        y=p.transform(x,dict(kind='input_zero',axes=['tx'],repeat=0),[31,32])
        self.assertFalse(y['tx'].any())
        for k in x:
            torch.testing.assert_close(x[k],before[k])
            if k!='tx':torch.testing.assert_close(y[k],x[k])

    def test_temporal_mean_removes_variation_only_within_window(self):
        x=self.inputs();y=p.transform(x,dict(kind='time_mean',axes=list(p.TEMPORAL),repeat=0),[31,32])
        for k in p.TEMPORAL:
            torch.testing.assert_close(y[k][:,:,0],y[k][:,:,-1])
            torch.testing.assert_close(y[k].mean(2),x[k].mean(2))

    def test_marginal_reconstruction_and_corruption_guard(self):
        result=p.input_audit(self.views,self.audit,self.ctx['arr']);self.assertIn('tx',result)
        bad={k:v.copy() for k,v in self.views.items()};bad['tx']+=.1
        with self.assertRaises(AssertionError):p.input_audit(bad,self.audit,self.ctx['arr'])

    def test_frozen_cases_and_gradient_probe_do_not_update_parameters(self):
        model=self.model();before={k:v.clone() for k,v in model.state_dict().items()}
        rows=p.activation_probe(model,self.views,[31,32],torch.device('cpu'))
        self.assertEqual(len(rows),3)
        self.assertTrue(all(np.isfinite(r['day_gradient_rms']) for r in rows))
        self.assertTrue(any(r['day_gradient_rms']>0 for r in rows))
        pred,error=predict_cases(model,self.views,np.array([31,32]),torch.device('cpu'),p.cases(1),batch_size=1)
        self.assertEqual(len(pred),20);self.assertLessEqual(error,1e-6)
        for k,v in model.state_dict().items():self.assertTrue(torch.equal(v,before[k]))
        self.assertTrue(all(v.grad is None for v in model.parameters()))

    def test_diagnostics_do_not_read_target_or_future_inputs(self):
        model=self.model();v={k:a.copy() for k,a in self.views.items()}
        for a in v.values():a[31:]=987.
        a,_=predict_cases(model,self.views,np.array([31]),torch.device('cpu'),p.cases(1))
        b,_=predict_cases(model,v,np.array([31]),torch.device('cpu'),p.cases(1))
        for (ac,ad),(bc,bd) in zip(a,b):np.testing.assert_array_equal(ac,bc);np.testing.assert_array_equal(ad,bd)

    def test_inner_plan_is_not_a_fitted_validation_result(self):
        plan=inner_plan(self.ctx)
        self.assertTrue(plan['status'].startswith('DESIGN ONLY'))
        self.assertEqual(plan['cutoff'],'2022-01-01')


if __name__=='__main__':unittest.main(verbosity=2)
