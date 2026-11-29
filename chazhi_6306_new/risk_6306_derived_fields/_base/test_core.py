import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from .data import band_index, LOWER, select_dates, prepare
from .synthetic import make_stage
from .model import Network, ARMS, state_digest
from .loss import aggregate, energy_deviance, normalizers, objective
from .metrics import alarm_weights, grade_probabilities, grade_truth, classify
from .train import fit, predict
from ..run import DEFAULTS
from .utils import sha, read_json, setup, safe_output, lock
from .baselines import build


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.stage=make_stage();cls.stats=cls.stage.train_stats()

    def test_energy_threshold_boundaries(self):
        np.testing.assert_array_equal(band_index([999,1000,9999,10000,99999,100000]),[-1,0,0,1,1,2])

    def test_target_mass_conservation_and_multievent(self):
        s=make_stage();s.events=pd.concat([s.events,s.events.iloc[[12]]],ignore_index=True)
        ids=np.arange(len(s.dates));c,e=s.targets(ids)
        self.assertEqual(int(c.sum()),len(s.events))
        self.assertAlmostEqual(float(e.sum()),float(s.events.energy_J.sum()),places=7)
        self.assertGreaterEqual(c.max(),2)
        self.assertTrue(np.array_equal(e>0,c>0))
        self.assertTrue((e>=c*LOWER[None,:,None,None,None]).all())

    def test_history_excludes_target_and_future(self):
        s=make_stage();old=s.inputs([25])
        for a in s.views.values():a[25:]=1e6
        new=s.inputs([25])
        for key in old:np.testing.assert_array_equal(old[key],new[key])

    def test_train_mark_statistics_ignore_future(self):
        s=make_stage();old=s.train_stats()
        s.events.loc[s.events.day_index>=s.evaluation.min(),'energy_J']*=1e8
        self.assertEqual(old,s.train_stats())

    def test_full_calendar_and_purged_development(self):
        dates=pd.date_range('2020-02-14','2024-01-18').strftime('%Y-%m-%d').to_numpy()
        ta,a=select_dates(dates,'A');tb,b=select_dates(dates,'B');train,val=select_dates(dates,'DEV')
        self.assertEqual(len(a),181);self.assertEqual(len(b),201)
        self.assertEqual(dates[b[-1]],'2024-01-17')
        self.assertLess(ta.max(),a.min());self.assertLess(tb.max(),b.min())
        self.assertLess(train.max(),val.min()-10)

    def test_prepare_manifest_accepts_numpy_string_dates(self):
        # Exercise prepare(), which --synthetic bypasses. Only external source
        # loading and the expensive spatial history builder use small fixtures.
        dates=pd.date_range('2021-12-01','2024-01-18').strftime('%Y-%m-%d').to_numpy().astype(str)
        self.assertIsInstance(dates[0],np.str_)
        area=np.ones((1,1))
        arr=dict(dates=dates,cell_area_m2=area,x_edges=np.array([0.,1.]),y_edges=np.array([0.,1.]))
        events=pd.DataFrame(dict(day_index=[15,16,17],energy_J=[2000.,20000.,200000.],
                                 z=[.5,.5,.5],x_index=[0,0,0],y_index=[0,0,0]))
        samples=pd.DataFrame(dict(target_index=np.arange(len(dates)),usable=True))
        raw=dict(arr=arr,events=events,samples=samples,fingerprints={})
        base=dict(views={'xy':np.zeros((len(dates),1,1,1),np.float32)},
                  area=area,audit={'z_edges':[0.,1.]})
        reports=pd.DataFrame([dict(date='2022-12-30',source_row=1,advance_m=1.,stop_opinion=0.,
                                  advance_valid=1,opinion_valid=1,position_valid=0,cumulative_m=0.)])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);monitor=root/'input_6306_daily_xy/daily_manifest.csv'
            monitor.parent.mkdir(parents=True)
            pd.DataFrame(dict(date=dates,monitoring_status='unknown')).to_csv(monitor,index=False)
            with patch('risk_6306_derived_fields._base.data.load_source',return_value=raw), \
                 patch('risk_6306_derived_fields._base.data.load_reports',return_value=(reports,{}, {}, {})), \
                 patch('risk_6306_derived_fields._base.data.prepare_stage',return_value=base):
                stages,fingerprints=prepare(root,'full',root/'audit',source_run=root/'source',period_names=['DEV','A','B'])
            manifest=pd.read_csv(root/'audit/sample_manifest.csv')
            expected=(pd.to_datetime(manifest.date)-pd.Timedelta(days=2)).dt.strftime('%Y-%m-%d')
            self.assertEqual(manifest.latest_allowed_report.tolist(),expected.tolist())
            expected_history=(pd.to_datetime(manifest.date)-pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d')
            self.assertEqual(manifest.history_end.tolist(),expected_history.tolist())
            self.assertEqual([s.name for s in stages],['DEV','A','B'])
            self.assertEqual([len(s.evaluation) for s in stages[1:]],[181,201])
            self.assertLess(stages[0].train.max(),stages[0].evaluation.min()-10)
            self.assertLess(str(stages[0].dates[stages[0].evaluation[-1]]),'2023-01-01')
            dev_events=pd.read_csv(root/'audit/DEV_event_targets.csv')
            self.assertTrue((dev_events.day_index<=stages[0].evaluation[-1]).all())
            self.assertEqual(len(manifest),sum(len(s.train)+len(s.evaluation) for s in stages))
            self.assertEqual(fingerprints[str(monitor.resolve())],sha(monitor))
            boundary=manifest[(manifest.period=='A') & (manifest.date=='2023-01-01')].iloc[0]
            self.assertEqual(boundary.latest_allowed_report,'2022-12-30')
            lineage=pd.read_csv(root/'audit/report_frame_lineage.csv')
            self.assertEqual(lineage.loc[lineage.frame_date=='2022-12-31','report_date'].item(),'2022-12-30')

    def test_weighted_ties_exact_budget(self):
        volume=np.array([1.,2.,7.,0.]);mass=volume*3
        weights=alarm_weights(mass,volume,[.1,.5,1])
        np.testing.assert_allclose(weights[:,:3],np.array([.1,.5,1])[:,None]*np.ones((3,3)))
        np.testing.assert_allclose(weights@volume,[1,5,10])
        rounded=(volume*.003212375).astype(np.float32)
        np.testing.assert_allclose(alarm_weights(rounded,volume,[.05])[0,:3],.05)

    def test_density_not_cell_mass_sorting(self):
        weights=alarm_weights(np.array([2.,10.]),np.array([1.,10.]),[1/11])
        np.testing.assert_allclose(weights,[[1,0]])

    def test_grade_probabilities_and_aggregation_order(self):
        rates=np.array([[[.1,.1],[.2,.2],[.3,.3]]])
        p=grade_probabilities(rates)
        np.testing.assert_allclose(p.sum(-1),1)
        self.assertAlmostEqual(grade_probabilities(rates.sum(2))[0,3],1-np.exp(-.6))
        self.assertNotAlmostEqual(grade_probabilities(rates.sum(2))[0,3],p[0,:,3].sum())

    def test_all_zero_prediction_classification_keeps_four_classes(self):
        count=np.zeros((5,3));rates=np.zeros_like(count)
        row,cm,cal=classify(count,rates,'day')
        self.assertEqual(cm[0,0],5);self.assertEqual(row['macro_F1'],.25)
        self.assertTrue(np.isnan(row['grade3_recall']))

    def test_sum_pooling_preserves_odd_shape_totals(self):
        a=torch.arange(2*3*3*5*7).reshape(2,3,3,5,7).float()
        for scale in (1,2,4,'day'):
            torch.testing.assert_close(aggregate(a,scale).sum((2,3,4)),a.sum((2,3,4)))

    def test_energy_deviance_zero_support_and_mean_optimum(self):
        y=torch.tensor([0.,1.,10.]);mu=torch.tensor([2.],requires_grad=True)
        d=energy_deviance(mu,y).mean();self.assertTrue(torch.isfinite(d));d.backward()
        self.assertLess(mu.grad.item(),0)
        m=torch.tensor([float(y.mean())],requires_grad=True)
        energy_deviance(m,y).mean().backward();self.assertAlmostEqual(m.grad.item(),0,places=5)

    def test_all_arms_paired_backbone_and_coupled_bounds(self):
        stage=self.stage;stats=self.stats;x={k:torch.from_numpy(a) for k,a in stage.inputs([42,43]).items()}
        hashes=[]
        for arm in ARMS:
            model=Network(stage,stats,arm,4,42);hashes.append(state_digest(model.backbone));p=model(x)
            self.assertTrue(torch.isfinite(p['energy']).all())
            self.assertTrue((p['energy'][:,:,stage.volume==0]==0).all())
            if arm=='energy_only':self.assertNotIn('count',p)
            if arm in ('count_fixed','coupled'):
                ratio=p['energy']/p['count'].clamp_min(1e-30)
                active=torch.tensor(stage.volume>0)
                for j in range(3):
                    self.assertTrue((ratio[:,j,active]>=LOWER[j]*(1-1e-6)).all())
                    if j<2:self.assertTrue((ratio[:,j,active]<=LOWER[j+1]*(1+1e-6)).all())
        self.assertEqual(len(set(hashes)),1)

    def test_gradient_paths(self):
        s=self.stage;norms=normalizers(s,self.stats);c,e=s.targets([20,21]);x={k:torch.from_numpy(a) for k,a in s.inputs([20,21]).items()}
        for arm in ARMS:
            m=Network(s,self.stats,arm,4,42)
            loss,parts=objective(m(x),torch.tensor(c),torch.tensor(e,dtype=torch.float32),arm,norms)
            loss.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in m.backbone.parameters() if p.grad is not None),0)
            self.assertEqual(set(parts),{'count'} if arm=='count_fixed' else {'energy'} if arm=='energy_only' else {'count','energy'})

    def test_recent_baseline_causality(self):
        s=make_stage();target=int(s.evaluation[0])
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);build(s,p/'old')
            s.events.loc[s.events.day_index>=target,'energy_J']*=100
            build(s,p/'new')
            with np.load(p/'old/SYN_recent10.npz') as a,np.load(p/'new/SYN_recent10.npz') as b:
                np.testing.assert_array_equal(a['energy'][0],b['energy'][0])

    def test_output_ownership_and_config_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);setup(p/'run',{'a':1});setup(p/'run',{'a':1})
            with self.assertRaises(ValueError):setup(p/'run',{'a':2})
            with self.assertRaises(ValueError):safe_output(p/'data/x',p)

    def test_lock_released_on_early_return_and_exception(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';lockfile=Path(temp)/'.run.count_energy.lock'
            def early():
                with lock(root):return
            early();self.assertFalse(lockfile.exists())
            with self.assertRaises(RuntimeError):
                with lock(root):raise RuntimeError('test interruption')
            self.assertFalse(lockfile.exists())
            with lock(root):
                with self.assertRaises(ValueError):
                    with lock(root):pass

    def test_exact_epoch_resume_and_prediction_reload(self):
        s=self.stage;stats=self.stats;norms=normalizers(s,stats)
        settings=dict(DEFAULTS,epochs=2,hidden=4,batch_size=5,threads=1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            fit(root/'whole',s,stats,norms,'coupled',42,settings,'cpu','test')
            fit(root/'resume',s,stats,norms,'coupled',42,settings,'cpu','test',stop_after=1)
            fit(root/'resume',s,stats,norms,'coupled',42,settings,'cpu','test')
            a=torch.load(root/'whole/model.pth',weights_only=True)['model']
            b=torch.load(root/'resume/model.pth',weights_only=True)['model']
            for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
            p=root/'prediction.npz';predict(root/'resume',s,s.evaluation,'cpu',p);old=sha(p)
            predict(root/'resume',s,s.evaluation,'cpu',p);self.assertEqual(old,sha(p))
            cfg=read_json(root/'resume/protocol.json');m=Network(s,stats,'coupled',4,42);m.load_state_dict(b);m.eval()
            with torch.no_grad():direct=m({k:torch.from_numpy(a) for k,a in s.inputs(s.evaluation[:5]).items()})
            with np.load(p) as saved:np.testing.assert_allclose(saved['energy'][:5],direct['energy'].numpy(),rtol=1e-6)


if __name__=='__main__':
    unittest.main(verbosity=2)
